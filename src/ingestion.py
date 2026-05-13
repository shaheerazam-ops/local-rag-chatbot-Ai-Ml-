from langchain_community.document_loaders import DirectoryLoader , TextLoader ,PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from wiki_ingest import load_wiki_topics
import pickle
# Load data
# text loader
txt_loader = DirectoryLoader(
    "data/",
    glob="**/*.txt", #(for all text files if pdf we go with pdf)
    loader_cls = TextLoader
)

#pdf loader

pdf_loader = DirectoryLoader(
    "data/",
    glob = "**/*.pdf",
    loader_cls = PyPDFLoader
)

topics = [
    "Machine learning",
    "Deep learning",
    "Neural network",
    "Supervised learning",
    "Unsupervised learning",
    "Reinforcement learning"
]

wiki_docs = load_wiki_topics(topics)

documents = txt_loader.load() + pdf_loader.load() + wiki_docs

print(f"loaded{len(documents)} documents")        
# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)

print("Chunks:", len(chunks))

# Embeddings

embeddings = OllamaEmbeddings(model="nomic-embed-text")
# Store vector DB
db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="db"
)

print("✅ Vector DB created")


with open("chunks.pkl","wb")as f:
    pickle.dump(chunks,f)