import weaviate
from weaviate.classes.config import Configure, Property, DataType
from app.core.config import settings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_weaviate.vectorstores import WeaviateVectorStore
import os

_CLIENT = None

def get_weaviate_client():
    global _CLIENT
    # Return existing client if connected (simple singleton pattern for local dev)
    if _CLIENT and _CLIENT.is_connected():
        return _CLIENT

    # Try local docker first (8080)
    try:
        host = settings.WEAVIATE_URL.split("://")[1].split(":")[0]
        port = int(settings.WEAVIATE_URL.split(":")[-1])
        # print(f"Attempting to connect to Weaviate at {host}:{port}...")
        client = weaviate.connect_to_local(
            host=host,
            port=port,
            grpc_port=50051
        )
        client.get_meta()
        print("Connected to Local Weaviate (Docker).")
        _CLIENT = client
        return client
    except Exception:
        pass

    # Try connecting to existing Embedded instance (usually 8079)
    try:
        print("Attempting to connect to running Embedded Weaviate at 8079...")
        client = weaviate.connect_to_local(
            host="127.0.0.1",
            port=8079,
            grpc_port=50050
        )
        client.get_meta()
        print("Connected to running Embedded Weaviate.")
        _CLIENT = client
        return client
    except Exception as e:
        print(f"Could not connect to running embedded: {e}. Spawning new embedded...")
        
        # Fallback to embedded
        # For embedded, we need to ensure the data path is writable
        client = weaviate.connect_to_embedded(
            version="1.27.0",
            persistence_data_path="./data/weaviate-embedded"
        )
        print("Connected to Embedded Weaviate.")
        _CLIENT = client
        return client

def get_langchain_vectorstore():
    client = get_weaviate_client()
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    return WeaviateVectorStore(
        client=client,
        index_name="Document",
        text_key="content",
        embedding=embeddings,
    )

def init_schema():
    client = get_weaviate_client()
    # Don't close client here as we might reuse it
    if not client.collections.exists("Document"):
        client.collections.create(
            name="Document",
            properties=[
                Property(name="content", data_type=DataType.TEXT),
                Property(name="source", data_type=DataType.TEXT),
            ],
        )
        print("Schema created.")
