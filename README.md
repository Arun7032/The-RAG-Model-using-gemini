
# 📄 RAG System using Gemini 2.5 Flash

A Retrieval-Augmented Generation (RAG) system that allows users to ask questions about a PDF document.  
The system retrieves relevant document chunks using FAISS vector similarity search and generates grounded answers using Google Gemini 2.5 Flash.

---

## 🚀 Features

- 📄 PDF-based Question Answering
- 🔎 Vector similarity search using FAISS
- 🧠 Local embeddings using MiniLM (HuggingFace)
- 🤖 Answer generation using Gemini 2.5 Flash
- 🔐 Secure API key handling using .env
- 🧱 Modern LangChain LCEL pipeline

---

## 🏗 Architecture

User Question  
⬇  
MiniLM Embedding (Local)  
⬇  
FAISS Vector Search  
⬇  
Top-k Relevant Chunks  
⬇  
Gemini 2.5 Flash  
⬇  
Final Grounded Answer  

---

## 📁 Project Structure

rag_project/
│
├── data/
│ └── data.pdf
├── index/
├── ingest.py
├── query.py
├── .env
├── requirements.txt
└── README.md
