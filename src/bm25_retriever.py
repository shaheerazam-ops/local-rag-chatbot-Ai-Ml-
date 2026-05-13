from rank_bm25 import BM25Okapi
import pickle

# load chunks 

def load_chunks():
    with open("chunks.pkl","rb")as f:
        return pickle.load(f)

# build bm25

def build_bm25():
    docs = load_chunks()

    tokenized_docs = [doc.page_content.split(" ") for doc in docs]
    bm25 = BM25Okapi(tokenized_docs)

    return bm25 , docs