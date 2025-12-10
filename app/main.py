from fastapi import FastAPI, HTTPException
from app.models.schemas import IngestResponse, ChatRequest, ChatResponse
from app.services.ingestion import ingest_document
from app.services.rag_graph import build_rag_graph
from app.services.hyde_graph import build_hyde_graph
from app.core.vectorstore import init_schema
import os

app = FastAPI(title="Debyez AI RAG")

@app.on_event("startup")
async def startup_event():
    # Attempt to initialize schema on startup (wait for weaviate to be ready in real deploy)
    try:
        init_schema()
    except Exception as e:
        print(f"Warning: Could not initialize Weaviate schema: {e}")

@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(file_path: str = "ai-Tasks.pdf"):
    # In a real app, we'd accept file upload. Here we simplify to a path
    # Defaults to the task file if in current dir
    if not os.path.exists(file_path):
        # check in data dir
        file_path = os.path.join("data", file_path)
    
    if not os.path.exists(file_path):
        # check root
        if os.path.exists("ai-Tasks.pdf"):
            file_path = "ai-Tasks.pdf"
        else:
             raise HTTPException(status_code=404, detail="File not found")

    try:
        count = ingest_document(file_path)
        return IngestResponse(message="Ingestion successful", chunks_count=count)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        graph = build_rag_graph()
        result = graph.invoke({"question": request.question, "model": request.model})
        
        sources = list(set([doc.metadata.get("source", "unknown") for doc in result.get("context", [])]))
        return ChatResponse(answer=result["answer"], sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/chat/hyde", response_model=ChatResponse)
async def chat_hyde_endpoint(request: ChatRequest):
    try:
        graph = build_hyde_graph()
        result = graph.invoke({"question": request.question, "model": request.model})
        
        sources = list(set([doc.metadata.get("source", "unknown") for doc in result.get("context", [])]))
        return ChatResponse(answer=result["answer"], sources=sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
