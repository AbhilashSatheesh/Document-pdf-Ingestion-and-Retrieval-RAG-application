from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_weaviate.vectorstores import WeaviateVectorStore
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from app.core.config import settings
import weaviate

class HyDeState(TypedDict):
    question: str
    hypothetical_answer: str
    context: List[Document]
    answer: str
    model: str

from app.core.vectorstore import get_langchain_vectorstore

def get_vectorstore():
    return get_langchain_vectorstore()

def generate_hypothetical_answer(state: HyDeState):
    print(f"Generating hypothetical answer using {state.get('model', settings.OLLAMA_MODEL)}...")
    llm = OllamaLLM(model=state.get("model", settings.OLLAMA_MODEL), base_url=settings.OLLAMA_BASE_URL)
    
    template = """Please write a short scientific paper abstract to answer the question: {question}"""
    prompt = PromptTemplate.from_template(template)
    chain = prompt | llm
    
    hypothetical = chain.invoke({"question": state["question"]})
    return {"hypothetical_answer": hypothetical}

def retrieve_hyde(state: HyDeState):
    print(f"Retrieving using hypothetical answer")
    vectorstore = get_vectorstore()
    # Retrieve based on hypothetical answer
    docs = vectorstore.similarity_search(state["hypothetical_answer"], k=3)
    return {"context": docs}

def generate_final(state: HyDeState):
    print(f"Generating final answer using {state.get('model', settings.OLLAMA_MODEL)}...")
    llm = OllamaLLM(model=state.get("model", settings.OLLAMA_MODEL), base_url=settings.OLLAMA_BASE_URL)
    
    template = """Answer the question based only on the following context:
    {context}
    
    Question: {question}
    """
    prompt = PromptTemplate.from_template(template)
    context_str = "\n".join([doc.page_content for doc in state["context"]])
    chain = prompt | llm
    
    response = chain.invoke({"context": context_str, "question": state["question"]})
    return {"answer": response}

def build_hyde_graph():
    graph = StateGraph(HyDeState)
    
    graph.add_node("generate_hypothetical", generate_hypothetical_answer)
    graph.add_node("retrieve", retrieve_hyde)
    graph.add_node("generate", generate_final)
    
    graph.add_edge(START, "generate_hypothetical")
    graph.add_edge("generate_hypothetical", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    
    return graph.compile()
