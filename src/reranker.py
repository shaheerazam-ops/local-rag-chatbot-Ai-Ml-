import streamlit as st
from sentence_transformers import CrossEncoder

# ---------------- LOAD RERANKER ONLY ONCE ----------------
@st.cache_resource
def load_reranker():
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

reranker_model = load_reranker()

# ---------------- RERANK FUNCTION ----------------
def rerank(query, docs, threshold=0.3):

    pairs = [
        (query, doc.page_content)
        for doc in docs
    ]

    scores = reranker_model.predict(pairs)

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # filter low quality docs
    filtered = [
        doc
        for doc, score in ranked
        if score > threshold
    ]

    return filtered if filtered else docs