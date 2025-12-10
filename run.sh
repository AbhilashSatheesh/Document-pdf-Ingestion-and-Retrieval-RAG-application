#!/bin/bash
echo "Checking for Ollama..."
if ! command -v ollama &> /dev/null; then
    echo "Error: Ollama is not installed. Please install it from https://ollama.com/"
    exit 1
fi

echo "Starting Debyez RAG Application..."
echo "Backend API: http://localhost:8000/docs"
echo "Frontend UI: http://localhost:8501"

# Activate venv
source venv/bin/activate

# Trap CTRL+C to kill both background processes
trap "kill 0" EXIT

# Start Backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload &

# Wait for backend to be ready
echo "Waiting for backend to start..."
sleep 5

# Start Frontend
venv/bin/streamlit run streamlit_app.py --server.runOnSave true

wait
