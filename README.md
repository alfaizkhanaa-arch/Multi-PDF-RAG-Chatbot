<div align="center">

# 📚 Multi-PDF Q&A Chatbot

### ⚡ Powered by RAG + Groq + LangChain

Upload multiple PDFs and ask questions across ALL documents simultaneously.
Get accurate answers with source citations — PDF name + page number!

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-v1.0-green?logo=chainlink&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3--70B-orange?logo=meta&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

[Features](#-features) •
[Demo](#-demo) •
[Architecture](#-architecture) •
[Installation](#%EF%B8%8F-installation) •
[Usage](#-usage) •
[Tech Stack](#-tech-stack) •
[Contributing](#-contributing)

</div>

---

## ❓ Problem Statement

Large Language Models (LLMs) are powerful but have critical limitations:

| Problem | Description |
|---------|-------------|
| ❌ **No Private Data Access** | LLMs can't read your PDFs, reports, or documents |
| ❌ **Hallucinations** | LLMs generate confident but incorrect answers |
| ❌ **Knowledge Cutoff** | LLMs don't know about recent documents |
| ❌ **Single Document** | Most tools only handle one document at a time |

## ✅ Our Solution

A **RAG-powered chatbot** that:
- 📚 Handles **multiple PDFs** simultaneously
- 🔍 Searches across **ALL documents** for every question
- 📌 Shows **source citations** (PDF name + page number)
- 🚫 Prevents **hallucinations** through context grounding
- ⚡ Delivers **ultra-fast** responses using Groq

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📄 **Multi-PDF Upload** | Upload unlimited PDF documents at once |
| 🔍 **Cross-Document Search** | AI searches across ALL PDFs for every question |
| 📌 **Source Citations** | Every answer shows: `📄 Report.pdf — Page 7` |
| 💬 **Chat Interface** | Clean conversational UI with chat history |
| ⚡ **Ultra-Fast** | Groq LLaMA 3.3-70B delivers answers in < 2 seconds |
| 🗄️ **Persistent Storage** | ChromaDB saves vectors — no re-embedding on restart |
| 🗑️ **File Management** | View uploaded PDFs & clear all with one click |
| 🆓 **100% Free** | No paid APIs needed — Groq free tier + HuggingFace |

---

## 🎬 Demo

### 📸 Screenshots

<details>
<summary>🏠 Home Screen</summary>
