# rag_pipeline.py
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# ── Embeddings (shared) ───────────────────────────────────
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# ── Load Single PDF ───────────────────────────────────────
def load_pdf(pdf_path: str, pdf_name: str):
    """Load PDF and tag each chunk with filename"""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    #  Add filename to metadata
    for doc in documents:
        doc.metadata["source_file"] = pdf_name

    print(f"✅ Loaded: {pdf_name} ({len(documents)} pages)")
    return documents

# ── Split Documents ───────────────────────────────────────
def split_documents(documents):
    """Split into chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks")
    return chunks

# ── Add to Vector Store ───────────────────────────────────
def add_to_vectorstore(chunks, persist_dir="./chroma_db"):
    """Add new chunks to existing vector store"""
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )
    print(f"✅ Added {len(chunks)} chunks to ChromaDB")
    return vectorstore

# ── Load Existing Vector Store ────────────────────────────
def load_vectorstore(persist_dir="./chroma_db"):
    """Load existing ChromaDB vector store"""
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
    return vectorstore

# ── Prompt Template ───────────────────────────────────────
prompt_template = """
You are a helpful AI assistant that answers questions 
based ONLY on the provided PDF documents.

Rules:
- Use ONLY the context below to answer
- Mention which document the answer came from
- If answer not found, say:
  "I don't have this information in the uploaded documents."
- Be precise and concise

Context:
{context}

Question: {question}

Answer:
"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# ── Build RAG Chain ───────────────────────────────────────
def build_rag_chain(vectorstore):
    """Build RAG chain with Groq"""
    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.3-70b-versatile",
        temperature=0.1
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}   # Top 5 chunks from ALL PDFs
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    print("✅ Multi-PDF RAG Chain Ready!")
    return qa_chain

# ── Ask Question ──────────────────────────────────────────
def ask_question(qa_chain, question: str):
    """Query the multi-PDF RAG chain"""
    result = qa_chain.invoke({"query": question})

    answer = result["result"]
    source_docs = result["source_documents"]

    if not source_docs:
        return {
            "answer": "❌ No relevant info found.",
            "sources": []
        }

    #  Show: PDF filename + page number
    sources = list(set([
        f"📄 {doc.metadata.get('source_file', 'Unknown')} "
        f"— Page {doc.metadata.get('page', 'N/A')}"
        for doc in source_docs
    ]))

    return {
        "answer": answer,
        "sources": sources
    }