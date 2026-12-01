import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = "./docs"
DB_DIR = "./chroma_db"

all_docs = []
for file in os.listdir(DOCS_DIR):
    if file.endswith(".pdf"):
        loader = PyMuPDFLoader(os.path.join(DOCS_DIR, file))
        all_docs.extend(loader.load())

print(f"Loaded {len(all_docs)} pages from PDFs.")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(all_docs)
print(f"Split into {len(chunks)} chunks.")

embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_DIR
)
print("Ingestion complete! Vector database saved to ./chroma_db")