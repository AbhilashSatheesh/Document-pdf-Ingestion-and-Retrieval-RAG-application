# Debyez RAG Application

A comprehensive Document Ingestion and Retrieval (RAG) application with an Agentic workflow, built using FastAPI, LangGraph, Weaviate, and Streamlit.

## Features
-   **Document Ingestion**: Upload and index PDFs into a vector database.
-   **RAG Chat**: Standard retrieval-augmented generation.
-   **HyDe Mode**: Advanced "Hypothetical Document Embeddings" for better retrieval accuracy.
-   **Evaluation**: Built-in dashboard to measure RAG performance (Precision, Recall, Faithfulness).

## Prerequisites
-   **Python 3.10+**
-   **Ollama**: For local LLM inference (install from [ollama.com](https://ollama.com)).
-   **Docker** (Optional): For running a dedicated Weaviate instance (app falls back to embedded mode if Docker is missing).

## Quick Start

1.  **Clone & Setup**:
    ```bash
    git clone git@github.com:AbhilashSatheesh/Document-pdf-Ingestion-and-Retrieval-RAG-application.git
    cd Debyez
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **Pull LLM Model**:
    ```bash
    ollama pull tinyllama   # fast, default
    ollama pull llama3.2    # better quality
    ```

3.  **Run Application**:
    ```bash
    ./run.sh
    ```
    This launches both the Backend API (`http://localhost:8000`) and the Frontend UI (`http://localhost:8501`).

## Usage
Open **[http://localhost:8501](http://localhost:8501)** in your browser.
-   **Upload**: Drag & drop a PDF to ingest it.
-   **Chat**: Select your mode (Standard vs HyDe) and model, then ask questions.
-   **Evaluate**: Click "Run Evaluation" to grade the system.

---
**⚠️ Note on Evaluation**: 
Running the automated evaluation (Ragas) locally requires a capable "Judge" model to grade the answers. Smaller models like `tinyllama` or `llama3.2` are often too inconsistent for this complex task and may return scores of **0.0**. For reliable evaluation results, please strictly use a larger local model (e.g., `mistral` 7B) or configure an external provider like GPT-4.
