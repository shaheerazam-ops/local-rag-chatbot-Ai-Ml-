import streamlit as st
import pickle

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

# ---------------- LOAD EVERYTHING ONLY ONCE ----------------
@st.cache_resource
def load_retrieval_system():

    # -------- EMBEDDINGS --------
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    # -------- VECTOR DB --------
    db = Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )

    # -------- LOAD CHUNKS --------
    with open("chunks.pkl", "rb") as f:
        docs = pickle.load(f)

    # -------- BM25 --------
    tokenized_docs = [
        doc.page_content.split()
        for doc in docs
    ]

    bm25 = BM25Okapi(tokenized_docs)

    return db, bm25, docs

# cached objects
db, bm25, docs = load_retrieval_system()

# ---------------- HYBRID RETRIEVAL ----------------
def retrieve(query, k=5):

    # -------- VECTOR SEARCH --------
    semantic_results = db.similarity_search(
        query,
        k=k
    )

    # -------- BM25 SEARCH --------
    tokenized_query = query.split()

    bm25_scores = bm25.get_scores(tokenized_query)

    top_bm25_idx = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:k]

    bm25_results = [
        docs[i]
        for i in top_bm25_idx
    ]

    # -------- MERGE RESULTS --------
    combined = semantic_results + bm25_results

    # remove duplicates
    unique_docs = []

    seen = set()

    for doc in combined:

        if doc.page_content not in seen:

            unique_docs.append(doc)

            seen.add(doc.page_content)

    return unique_docs[:k]