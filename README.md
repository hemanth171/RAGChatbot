# 🤖 RAG-Based Document Chatbot

A powerful Retrieval-Augmented Generation (RAG) chatbot that allows you to upload documents and have intelligent conversations with them. Built using open-source libraries and HuggingFace APIs.

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [How It Works](#-how-it-works)
- [Configuration](#-configuration)
- [Usage Guide](#-usage-guide)
- [Advanced Features](#-advanced-features)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)

## ✨ Features

- **Multi-Format Support**: Upload PDF, TXT, and DOCX documents
- **Hybrid Retrieval**: Combines dense (semantic) and sparse (BM25) search for better accuracy
- **Conversational Memory**: Maintains conversation context with buffer and summary memory options
- **Context Window Management**: Intelligent token management for optimal performance
- **Open Source**: Built entirely with open-source libraries
- **HuggingFace Integration**: Uses HuggingFace models for embeddings and LLM inference
- **Interactive UI**: Beautiful Streamlit interface for easy interaction
- **Persistent Storage**: ChromaDB for efficient vector storage and retrieval

## 🏗️ Architecture

```
┌─────────────┐
│   Document  │
│   Upload    │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│  Document       │
│  Processing     │  → Chunk into segments
│  (PDF/TXT/DOCX) │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Embedding      │
│  Generation     │  → Convert to vectors
│  (SentenceT.)   │
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Vector Store   │
│  (ChromaDB)     │  → Store embeddings
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  Hybrid         │
│  Retrieval      │  → Dense + Sparse
│  (BM25 + Vector)│
└──────┬──────────┘
       │
       ▼
┌─────────────────┐
│  LLM Response   │
│  Generation     │  → HuggingFace API
│  (Zephyr/etc)   │
└─────────────────┘
```

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) HuggingFace API token for better rate limits

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd RAGBasedChatbot
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Set Up Environment Variables (Optional)

```bash
cp .env.example .env
# Edit .env and add your HuggingFace token
```

## 🚀 Quick Start

### Running the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

### Basic Usage Flow

1. **Upload Documents**: Click "Browse files" in the sidebar and select your documents
2. **Process Documents**: Click "Process Documents" to index them
3. **Start Chatting**: Type your questions in the chat interface
4. **View Results**: See AI-generated responses based on your documents

## 📁 Project Structure

```
RAGBasedChatbot/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── config.yaml                     # Configuration file
├── .env.example                    # Environment variables template
├── .gitignore                      # Git ignore file
│
├── src/
│   ├── document_processor/         # Document loading and chunking
│   │   ├── __init__.py
│   │   └── document_loader.py
│   │
│   ├── embedding/                  # Embedding generation and vector store
│   │   ├── __init__.py
│   │   └── embedder.py
│   │
│   ├── retrieval/                  # Hybrid retrieval system
│   │   ├── __init__.py
│   │   └── hybrid_retriever.py
│   │
│   ├── memory/                     # Conversation memory management
│   │   ├── __init__.py
│   │   └── conversation_memory.py
│   │
│   └── ui/                         # Chatbot LLM interface
│       ├── __init__.py
│       └── chatbot.py
│
├── data/
│   ├── uploaded_docs/              # Uploaded documents storage
│   │   └── sample_document.txt     # Example document
│   └── vector_store/               # ChromaDB persistence
│
├── docs/                           # Documentation files
└── tests/                          # Test files
```

## 🔍 How It Works

### 1. Document Processing

The `DocumentLoader` class handles multiple document formats:

```python
from src.document_processor import DocumentLoader

loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
chunks = loader.process_document("path/to/document.pdf")
```

**Features:**
- Supports PDF, TXT, and DOCX formats
- Intelligent chunking with overlap for context preservation
- Metadata extraction for better retrieval

### 2. Embedding Generation

Uses Sentence Transformers to create semantic embeddings:

```python
from src.embedding import EmbeddingManager

embedder = EmbeddingManager(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
embedder.add_documents(chunks, collection_name="documents")
```

**Key Points:**
- Fast and efficient sentence embeddings
- Persistent storage with ChromaDB
- Cosine similarity for semantic search

### 3. Hybrid Retrieval

Combines dense (vector) and sparse (BM25) search:

```python
from src.retrieval import HybridRetriever

retriever = HybridRetriever(embedder, alpha=0.5)
results = retriever.hybrid_search(query, top_k=5)
```

**Why Hybrid?**
- Dense search captures semantic meaning
- Sparse search captures exact keyword matches
- Alpha parameter balances both approaches (0.5 = equal weight)

### 4. Conversation Memory

Maintains conversation context:

```python
from src.memory import ConversationMemory

memory = ConversationMemory(memory_type="buffer", max_messages=10)
memory.add_message("user", "What is RAG?")
memory.add_message("assistant", "RAG stands for...")
```

**Memory Types:**
- **Buffer Memory**: Keeps last N messages
- **Summary Memory**: Summarizes old messages to save tokens

### 5. LLM Response Generation

Uses HuggingFace Inference API:

```python
from src.ui.chatbot import ChatbotLLM

chatbot = ChatbotLLM(model_name="HuggingFaceH4/zephyr-7b-beta")
response = chatbot.chat(query, context, conversation_history)
```

## ⚙️ Configuration

Edit `config.yaml` to customize:

```yaml
document_processing:
  chunk_size: 1000          # Size of text chunks
  chunk_overlap: 200        # Overlap between chunks

embedding:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  
retrieval:
  hybrid_alpha: 0.5         # 0=sparse only, 1=dense only
  top_k: 5                  # Number of chunks to retrieve

llm:
  default_model: "HuggingFaceH4/zephyr-7b-beta"
  max_tokens: 512
  temperature: 0.7

memory:
  type: "buffer"            # "buffer" or "summary"
  max_messages: 10
```

## 📖 Usage Guide

### Uploading Documents

1. Click "Browse files" in the sidebar
2. Select one or more documents (PDF, TXT, DOCX)
3. Click "Process Documents"
4. Wait for processing to complete

### Asking Questions

Simply type your question in the chat input:

```
User: What is machine learning?
AI: Based on the documents, machine learning is a subset of AI...
```

### Advanced Queries

- **Multi-hop reasoning**: "How does RAG differ from traditional ML?"
- **Summarization**: "Summarize the main points about deep learning"
- **Comparison**: "Compare supervised and unsupervised learning"

### Adjusting Settings

In the sidebar:
- **Number of retrieved chunks**: More chunks = more context but slower
- **Temperature**: Lower = more focused, Higher = more creative
- **Model selection**: Choose different LLMs for different use cases

### Debug Mode

Expand "View Retrieved Context" to see:
- Which chunks were retrieved
- Relevance scores
- Source metadata

## 🎯 Advanced Features

### Custom Embeddings

Replace the embedding model:

```python
embedder = EmbeddingManager(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
```

### Fine-tune Retrieval

Adjust hybrid search alpha:

```python
# More semantic search
retriever = HybridRetriever(embedder, alpha=0.8)

# More keyword search
retriever = HybridRetriever(embedder, alpha=0.2)
```

### Context Window Optimization

```python
from src.memory import ContextWindowManager

context_manager = ContextWindowManager(max_tokens=4000)
truncated = context_manager.truncate_context(context, query)
```

### Multiple Collections

Organize documents by topic:

```python
embedder.add_documents(chunks, collection_name="research_papers")
embedder.add_documents(chunks, collection_name="documentation")
```

## 🐛 Troubleshooting

### Common Issues

**Problem**: "Model not found" error

```
Solution: Check your internet connection and HuggingFace API status
```

**Problem**: Slow document processing

```
Solution: Reduce chunk_size in config.yaml or process fewer documents
```

**Problem**: Poor retrieval quality

```
Solution: 
1. Adjust hybrid_alpha (try 0.3-0.7 range)
2. Increase top_k for more context
3. Use better quality documents with clear text
```

**Problem**: Out of memory errors

```
Solution:
1. Reduce chunk_size
2. Process documents in smaller batches
3. Use a smaller embedding model
```

### Performance Tips

1. **Use HuggingFace Token**: Better rate limits and faster inference
2. **Optimize Chunk Size**: 500-1500 characters works well for most documents
3. **Clean Documents**: Remove headers, footers, and irrelevant content
4. **Batch Processing**: Process multiple documents at once

## 🎓 Learning Path

### Beginner

1. Start with the sample document
2. Ask simple factual questions
3. Experiment with different models
4. Try various chunk sizes

### Intermediate

1. Upload domain-specific documents
2. Adjust retrieval parameters
3. Explore different memory types
4. Build custom document collections

### Advanced

1. Implement custom retrievers
2. Add new document formats
3. Integrate different LLMs
4. Build evaluation metrics

## 📚 Key Technologies

- **LangChain**: Framework for LLM applications
- **ChromaDB**: Vector database for embeddings
- **Streamlit**: Web interface framework
- **Sentence Transformers**: Embedding models
- **HuggingFace**: LLM inference and models
- **BM25**: Sparse retrieval algorithm
- **PyPDF/pdfminer**: PDF processing
- **python-docx**: DOCX processing

## 🔗 Resources

- [LangChain Documentation](https://python.langchain.com/)
- [ChromaDB Docs](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [HuggingFace Models](https://huggingface.co/models)
- [Streamlit Docs](https://docs.streamlit.io/)

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

Built with open-source tools and libraries from the amazing AI community.

---

**Happy Chatting! 🚀**

For questions or issues, please open a GitHub issue or contact the maintainers.
