from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from ragas.llms import LangchainLLMWrapper
from langchain_ollama import OllamaLLM
from langchain_community.embeddings import HuggingFaceEmbeddings
from datasets import Dataset
from app.services.rag_graph import build_rag_graph
from app.core.config import settings
import numpy as np

def run_evaluation(model_name: str = None):
    # Use provided model or fall back to setting
    selected_model = model_name or settings.OLLAMA_MODEL
    print(f"Starting evaluation with model: {selected_model}")

    # 1. Define Test Data (Minimal example)
    questions = [
        "What are the preferred tools for the document QA application?", 
        "What metrics should be used for evaluation?"
    ]
    ground_truths = [
        "LangGraph or LangChain, and Weaviate.",
        "Retrieval accuracy, retrieval precision, contextual accuracy, contextual precision."
    ]
    
    # 2. Run Pipeline to get answers and contexts
    graph = build_rag_graph()
    
    answers = []
    contexts = []
    
    print("Running pipeline on test set...")
    for q in questions:
        result = graph.invoke({"question": q})
        answers.append(result["answer"])
        contexts.append([doc.page_content for doc in result["context"]])
        
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data)
    
    # 3. Evaluate using Ragas
    evaluator_llm = LangchainLLMWrapper(OllamaLLM(model=selected_model, base_url=settings.OLLAMA_BASE_URL))
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)

    print("Calculating metrics...")
    results_obj = evaluate(
        dataset=dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=evaluator_llm,
        embeddings=embeddings
    )
    
    # 4. Clean Results
    # Convert to dict and handle NaNs
    # Map to user requested names:
    # Retrieval Precision -> context_precision
    # Retrieval Accuracy -> context_recall (closest proxy)
    # Contextual Accuracy -> faithfulness (is it accurate to context?)
    # Contextual Precision -> answer_relevancy (is it precise/relevant to question?)
    
    final_results = {}
    
    # Helper to get mean safely
    def get_score(name):
        # Ragas v0.2 returns a Result object that works like a dict but values might be nan
        try:
            val = results_obj[name]
            if isinstance(val, list):
                # filter nans
                valid = [v for v in val if not np.isnan(v)]
                if not valid: return 0.0
                return float(np.mean(valid))
            return 0.0 if np.isnan(val) else float(val)
        except Exception:
            return 0.0

    final_results["Retrieval Precision"] = get_score("context_precision")
    final_results["Retrieval Accuracy"] = get_score("context_recall") 
    final_results["Contextual Accuracy"] = get_score("faithfulness")
    final_results["Contextual Precision"] = get_score("answer_relevancy")
    
    print(final_results)
    return final_results

if __name__ == "__main__":
    run_evaluation()
