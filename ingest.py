import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings # Switched to local
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

def process():
    if not os.path.exists('./data'):
        print("❌ Error: 'data' folder not found. Please create it and add PDFs.")
        return

    print("Step 1: Reading PDFs from /data...")
    loader = DirectoryLoader('./data', glob="./*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()
    
    if not docs:
        print("❌ Error: No PDF files found in the /data folder.")
        return

    print(f"Step 2: Splitting {len(docs)} pages into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    
    # 3. Use Local Embeddings (No API Key needed for this part!)
    # This model is small (approx 400MB) and runs on your CPU.
    print("Step 3: Generating local embeddings (this may take a minute)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # 4. Save to chroma_db folder
    # We delete the old folder first to prevent "mixing" old and new data
    import shutil
    if os.path.exists("./chroma_db"):
        shutil.rmtree("./chroma_db")

    Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory="./chroma_db"
    )
    print("✅ SUCCESS: AI Brain Updated locally! No API quota used.")

if __name__ == "__main__":
    process()