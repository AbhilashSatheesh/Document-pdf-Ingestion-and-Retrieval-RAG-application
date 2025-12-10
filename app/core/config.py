import os

class Settings:
    WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = "llama3.2" # Using a generic llama model name, user might need to pull it
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"

settings = Settings()
