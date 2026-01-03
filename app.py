import streamlit as st
import os
from pathlib import Path
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.document_processor import DocumentLoader
from src.embedding import EmbeddingManager
from src.retrieval import HybridRetriever
from src.memory import ConversationMemory, ContextWindowManager
from src.ui.chatbot import ChatbotLLM


st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)


@st.cache_resource
def initialize_components():
    doc_loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
    embedding_manager = EmbeddingManager(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        persist_directory="./data/vector_store"
    )
    retriever = HybridRetriever(embedding_manager, alpha=0.5)
    return doc_loader, embedding_manager, retriever


if 'memory' not in st.session_state:
    st.session_state.memory = ConversationMemory(memory_type="buffer", max_messages=10)

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'documents_loaded' not in st.session_state:
    st.session_state.documents_loaded = False

if 'hf_token' not in st.session_state:
    st.session_state.hf_token = None


st.title("🤖 RAG-Based Document Chatbot")
st.markdown("Upload your documents and have a conversation with them!")


with st.sidebar:
    st.header("⚙️ Configuration")
    
    hf_token = st.text_input(
        "HuggingFace API Token (Optional)", 
        type="password",
        help="For better performance, provide your HF token"
    )
    if hf_token:
        st.session_state.hf_token = hf_token
    
    st.info("💡 Using local Qwen 0.5B model (runs on your machine)")
    
    model_choice = st.selectbox(
        "Model Type",
        [
            "Local Model (Qwen 0.5B - Fast & Free)"
        ]
    )
    
    st.divider()
    
    st.header("📄 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload Documents (PDF, TXT, DOCX)",
        type=['pdf', 'txt', 'docx'],
        accept_multiple_files=True
    )
    
    if st.button("Process Documents", type="primary"):
        if uploaded_files:
            doc_loader, embedding_manager, retriever = initialize_components()
            
            with st.spinner("Processing documents..."):
                all_chunks = []
                save_dir = "./data/uploaded_docs"
                os.makedirs(save_dir, exist_ok=True)
                
                for uploaded_file in uploaded_files:
                    file_path = os.path.join(save_dir, uploaded_file.name)
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    chunks = doc_loader.process_document(file_path)
                    all_chunks.extend(chunks)
                
                embedding_manager.delete_collection("documents")
                num_chunks = embedding_manager.add_documents(all_chunks, "documents")
                
                st.session_state.documents_loaded = True
                st.success(f"✅ Processed {len(uploaded_files)} documents ({num_chunks} chunks)")
        else:
            st.warning("Please upload at least one document")
    
    st.divider()
    
    top_k = st.slider("Number of retrieved chunks", 1, 10, 5)
    temperature = st.slider("Response Temperature", 0.0, 1.0, 0.7)
    
    if st.button("Clear Chat History"):
        st.session_state.memory.clear()
        st.session_state.chat_history = []
        st.rerun()
    
    st.divider()
    
    doc_loader, embedding_manager, retriever = initialize_components()
    doc_count = embedding_manager.get_collection_count("documents")
    st.metric("Documents in Database", doc_count)


st.header("💬 Chat Interface")

if not st.session_state.documents_loaded and embedding_manager.get_collection_count("documents") == 0:
    st.info("👆 Please upload and process documents to start chatting!")
else:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                doc_loader, embedding_manager, retriever = initialize_components()
                
                context = retriever.retrieve_context(prompt, top_k=top_k)
                
                conversation_history = st.session_state.memory.format_history_for_prompt()
                
                chatbot = ChatbotLLM(
                    model_name=model_choice,
                    api_token=st.session_state.hf_token
                )
                
                response = chatbot.chat(
                    query=prompt,
                    context=context,
                    conversation_history=conversation_history,
                    temperature=temperature
                )
                
                st.markdown(response)
                
                st.session_state.memory.add_message("user", prompt)
                st.session_state.memory.add_message("assistant", response)
                st.session_state.chat_history.append({"role": "assistant", "content": response})


with st.expander("🔍 View Retrieved Context (Debug)"):
    if st.session_state.chat_history:
        if len(st.session_state.chat_history) > 0:
            last_user_msg = [msg for msg in st.session_state.chat_history if msg["role"] == "user"]
            if last_user_msg:
                doc_loader, embedding_manager, retriever = initialize_components()
                debug_results = retriever.hybrid_search(last_user_msg[-1]["content"], top_k=top_k)
                for i, result in enumerate(debug_results):
                    st.text(f"Chunk {i+1} (Score: {result['score']:.3f})")
                    st.text(result['text'][:300] + "...")
                    st.divider()
