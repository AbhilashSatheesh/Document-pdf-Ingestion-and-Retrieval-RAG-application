from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_weaviate.vectorstores import WeaviateVectorStore
from app.core.config import settings
import weaviate

def ingest_document(file_path: str):
    # 1. Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # 2. Split Text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # 3. Get Vectorstore (Centralized)
    from app.core.vectorstore import get_langchain_vectorstore
    
    vectorstore = get_langchain_vectorstore()
    
    # 4. Index
    vectorstore.add_documents(splits)
    
    # Note: We don't close the client here as it might be shared/embedded
    
    return len(splits)
