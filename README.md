# 🤖 Local RAG Chatbot

A fully local AI-powered RAG (Retrieval-Augmented Generation) chatbot built using Python, Ollama, ChromaDB, Hybrid Search, and Streamlit.

This project combines:
- Semantic Search
- BM25 Keyword Search
- Cross-Encoder Reranking
- Conversational Memory
- Wikipedia Ingestion
- Local LLM Inference

to create an intelligent chatbot capable of answering questions from custom knowledge sources.

---

# 🚀 Features

✅ Local LLM Inference using Ollama  
✅ Hybrid Retrieval (Vector + BM25)  
✅ Cross-Encoder Reranking  
✅ ChromaDB Vector Database  
✅ Streamlit Chat UI  
✅ Conversational Memory  
✅ Wikipedia Data Ingestion  
✅ Custom TXT Knowledge Base Support  
✅ Fast Semantic Search Pipeline  
✅ Modular RAG Architecture  

---

# 🧠 Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Ollama |
| Embeddings | Sentence Transformers |
| Vector DB | ChromaDB |
| Retrieval | Hybrid Search |
| Reranking | Cross Encoder |
| Backend | Python |
| Data Source | Wikipedia + TXT Files |

---

# 📂 Project Structure

```bash
LLM-PROJ/
│
├── data/
│   ├── anime_full.txt
│   ├── football_full.txt
│   ├── ml_full.txt
│   ├── nlp_full.txt
│   └── deep_learning_full.txt
│
├── src/
│   ├── app.py
│   ├── rag.py
│   ├── llm.py
│   ├── retriever.py
│   ├── reranker.py
│   ├── bm25_retriever.py
│   ├── ingestion.py
│   └── wiki_ingest.py
│
├── requirements.txt
├── README.md
└── .gitignore