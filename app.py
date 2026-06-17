# app.py
import streamlit as st
import tempfile
import os
import shutil
from rag_pipeline import (
    load_pdf , split_documents,
    add_to_vectorstore, load_vectorstore,
    build_rag_chain, ask_question
)

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="📚 Multi-PDF Q&A Chatbot",
    layout="wide"
)

st.title("📚 Multi-PDF Q&A Chatbot ⚡ Powered by Groq")
st.markdown("Upload **multiple PDFs** and ask questions across ALL of them!")

# ── Initialize Session State ──────────────────────────────
if "messages"     not in st.session_state:
    st.session_state.messages     = []
if "uploaded_pdfs" not in st.session_state:
    st.session_state.uploaded_pdfs = []
if "chain"        not in st.session_state:
    st.session_state.chain        = None
if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    # Model selector
    model = st.selectbox(
        "🤖 Groq Model",
        [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768"
        ]
    )

    st.divider()
    st.header("📁 Upload PDFs")

    # ── Multi-file uploader ───────────────────────────────
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True    # ✅ Multiple files!
    )

    if uploaded_files:
        new_files = [
            f for f in uploaded_files
            if f.name not in st.session_state.uploaded_pdfs
        ]

        if new_files:
            with st.spinner(f"🔄 Processing {len(new_files)} PDF(s)..."):
                all_chunks = []

                for uploaded_file in new_files:
                    # Save to temp file
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=".pdf"
                    ) as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name

                    # Process PDF
                    docs   = load_pdf(tmp_path, uploaded_file.name)
                    chunks = split_documents(docs)
                    all_chunks.extend(chunks)

                    # Track uploaded files
                    st.session_state.uploaded_pdfs.append(
                        uploaded_file.name
                    )
                    st.session_state.total_chunks += len(chunks)

                    os.unlink(tmp_path)

                # Add ALL new chunks to vector store
                vectorstore = add_to_vectorstore(all_chunks)

                # Build RAG chain
                st.session_state.chain = build_rag_chain(
                    vectorstore
                )

            st.success(
                f"✅ {len(new_files)} PDF(s) processed!"
            )

    # ── Show Uploaded PDFs ────────────────────────────────
    if st.session_state.uploaded_pdfs:
        st.divider()
        st.subheader("📋 Uploaded PDFs")
        for i, pdf_name in enumerate(
            st.session_state.uploaded_pdfs, 1
        ):
            st.write(f"{i}. 📄 {pdf_name}")

        st.info(
            f"📊 Total chunks: {st.session_state.total_chunks}"
        )

        # ── Clear All Button ──────────────────────────────
        if st.button("🗑️ Clear All PDFs", type="secondary"):
            # Remove ChromaDB
            if os.path.exists("./chroma_db"):
                shutil.rmtree("./chroma_db")

            # Reset session state
            st.session_state.uploaded_pdfs = []
            st.session_state.total_chunks  = 0
            st.session_state.chain         = None
            st.session_state.messages      = []
            st.rerun()

# ── Chat Interface ────────────────────────────────────────

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if question := st.chat_input(
    "💬 Ask anything across all your PDFs..."
):
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })
    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.chain:
        with st.chat_message("assistant"):
            with st.spinner("⚡ Searching across all PDFs..."):
                result  = ask_question(
                    st.session_state.chain, question
                )
                answer  = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                # ✅ Show which PDF + page answered
                if sources:
                    with st.expander("📌 Sources"):
                        for source in sources:
                            st.write(source)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })
    else:
        st.warning("⚠️ Please upload at least one PDF first!")