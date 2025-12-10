from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_weaviate.vectorstores import WeaviateVectorStore
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from app.core.config import settings
import weaviate

class RAGState(TypedDict):
    question: str
    context: List[Document]
    answer: str
    model: str

from app.core.vectorstore import get_langchain_vectorstore

def get_vectorstore():
    return get_langchain_vectorstore()

def retrieve(state: RAGState):
    print(f"Retrieving for: {state['question']}")
    vectorstore = get_vectorstore()
    # Retrieve top 3
    docs = vectorstore.similarity_search(state["question"], k=3)
    return {"context": docs}

def generate(state: RAGState):
    print(f"Generating answer using {state.get('model', settings.OLLAMA_MODEL)}...")
    llm = OllamaLLM(model=state.get("model", settings.OLLAMA_MODEL), base_url=settings.OLLAMA_BASE_URL)
    
    template = """Answer the question based only on the following context:
    {context}
    
    Question: {question}
    """
    
    prompt = PromptTemplate.from_template(template)
    
    # Simple formatting
    context_str = "\n".join([doc.page_content for doc in state["context"]])
    chain = prompt | llm
    
    response = chain.invoke({"context": context_str, "question": state["question"]})
    return {"answer": response}

def build_rag_graph():
    graph = StateGraph(RAGState)
    
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    
    return graph.compile()
