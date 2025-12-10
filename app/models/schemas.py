from pydantic import BaseModel

class IngestResponse(BaseModel):
    message: str
    chunks_count: int

class ChatRequest(BaseModel):
    question: str
    model: str = "llama3.2"

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
