import streamlit as st
import requests
import os
from evaluate import run_evaluation
import pandas as pd

# Page Config
st.set_page_config(page_title="Debyez RAG AI", page_icon="📝", layout="wide")

# Backend URL
API_URL = "http://localhost:8000"

st.title("📝 Debyez Document QA")

# Sidebar for Navigation & Upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    
    if uploaded_file is not None:
        # Check if this file has already been ingested in this session
        if st.session_state.get('last_uploaded_file') != uploaded_file.name:
            # Save the file temporarily
            save_path = os.path.join("data", uploaded_file.name)
            os.makedirs("data", exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            with st.spinner(f"Ingesting {uploaded_file.name}..."):
                try:
                    # Call API to ingest
                    response = requests.post(f"{API_URL}/ingest", params={"file_path": save_path})
                    if response.status_code == 200:
                        st.success(f"Ingestion Complete! Chunks: {response.json()['chunks_count']}")
                        st.session_state['last_uploaded_file'] = uploaded_file.name
                    else:
                        st.error(f"Error: {response.text}")
                except Exception as e:
                    st.error(f"Connection Error: {e}")
        else:
             st.success(f"File '{uploaded_file.name}' is ready.")

    st.markdown("---")
    st.header("Settings")
    mode = st.radio("Retrieval Mode", ["Standard RAG", "HyDe (Advanced)"])
    
    # Model Selector
    model_options = ["tinyllama", "llama3.2", "mistral", "gemma:2b", "gpt-4"]
    selected_model = st.selectbox("LLM Model", model_options, index=0)
    
    # We can't easily change the backend env var from here without an endpoint
    # For now, we will add a query param to the chat endpoint to override the model
    # Note: Requires updating the backend to accept model_name
    
    st.markdown("---")
    if st.button("Run Evaluation"):
        st.info(f"Running evaluation on test set using {selected_model}... This might take a while.")
        try:
             results = run_evaluation(model_name=selected_model)
             st.session_state['eval_results'] = results
        except Exception as e:
            st.error(f"Evaluation Failed: {e}")


# Main Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message:
             st.caption(f"Sources: {message['sources']}")

if prompt := st.chat_input("Ask a question about your document..."):
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Get Bot Response
    endpoint = "/chat" if mode == "Standard RAG" else "/chat/hyde"
    
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        try:
            response = requests.post(f"{API_URL}{endpoint}", json={"question": prompt, "model": selected_model})
            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
                sources = data["sources"]
                
                message_placeholder.markdown(answer)
                st.caption(f"Sources: {sources}")
                
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
            else:
                message_placeholder.error(f"Error: {response.text}")
        except Exception as e:
             message_placeholder.error(f"Connection Error: {e}")

# Evaluation Dashboard Section
if 'eval_results' in st.session_state:
    st.markdown("---")
    st.header("📊 Evaluation Results")
    results_obj = st.session_state['eval_results']
    # Convert EvaluationResult to a standard dict to use .get()
    # Ragas EvaluationResult behaves like a specific object, but we can usually cast to dict or access via keys
    try:
        results = dict(results_obj)
    except Exception:
        # Fallback if direct casting fails, though recent Ragas versions support it
        results = results_obj
    
    st.subheader("Results")
    
    # We now expect a clean dictionary from run_evaluation like:
    # {"Retrieval Precision": 0.5, "Retrieval Accuracy": ...}
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Retrieval Accuracy", f"{results.get('Retrieval Accuracy', 0):.4f}")
    col2.metric("Retrieval Precision", f"{results.get('Retrieval Precision', 0):.4f}")
    col3.metric("Contextual Accuracy", f"{results.get('Contextual Accuracy', 0):.4f}")
    col4.metric("Contextual Precision", f"{results.get('Contextual Precision', 0):.4f}")
    
    st.write("Detailed Breakdown:")
    st.write(results)
