# 📖 API Reference

Complete API documentation for the RAG-Based Document Chatbot.

## Table of Contents

- [Document Processor](#document-processor)
- [Embedding Manager](#embedding-manager)
- [Hybrid Retriever](#hybrid-retriever)
- [Conversation Memory](#conversation-memory)
- [Context Window Manager](#context-window-manager)
- [Chatbot LLM](#chatbot-llm)

---

## Document Processor

### `DocumentLoader`

Handles loading and chunking of documents in various formats.

**Location:** `src/document_processor/document_loader.py`

#### Constructor

```python
DocumentLoader(chunk_size: int = 1000, chunk_overlap: int = 200)
```

**Parameters:**
- `chunk_size` (int): Maximum number of characters per chunk. Default: 1000
- `chunk_overlap` (int): Number of overlapping characters between chunks. Default: 200

#### Methods

##### `load_document(file_path: str) -> Dict[str, any]`

Loads a document and extracts its text content.

**Parameters:**
- `file_path` (str): Path to the document file

**Returns:**
- Dict with keys:
  - `text` (str): Extracted text content
  - `metadata` (Dict): Document metadata

**Raises:**
- `ValueError`: If file format is not supported
- `Exception`: If document loading fails

**Example:**
```python
loader = DocumentLoader()
doc_data = loader.load_document("document.pdf")
print(doc_data['metadata']['num_pages'])
```

##### `chunk_text(text: str, metadata: Dict = None) -> List[Dict]`

Splits text into overlapping chunks.

**Parameters:**
- `text` (str): Text to chunk
- `metadata` (Dict, optional): Metadata to attach to each chunk

**Returns:**
- List[Dict]: List of chunk dictionaries with:
  - `text` (str): Chunk content
  - `metadata` (Dict): Chunk metadata including chunk_index, start_char, end_char

**Example:**
```python
chunks = loader.chunk_text("Long text...", {'source': 'doc.pdf'})
```

##### `process_document(file_path: str) -> List[Dict]`

Loads and chunks a document in one step.

**Parameters:**
- `file_path` (str): Path to document

**Returns:**
- List[Dict]: List of chunks with metadata

**Example:**
```python
chunks = loader.process_document("document.pdf")
for chunk in chunks:
    print(f"Chunk {chunk['metadata']['chunk_index']}: {chunk['text'][:50]}...")
```

---

## Embedding Manager

### `EmbeddingManager`

Manages document embeddings and vector storage using ChromaDB.

**Location:** `src/embedding/embedder.py`

#### Constructor

```python
EmbeddingManager(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    persist_directory: str = "./data/vector_store"
)
```

**Parameters:**
- `model_name` (str): HuggingFace model identifier for embeddings
- `persist_directory` (str): Directory for ChromaDB persistence

#### Methods

##### `create_collection(collection_name: str = "documents")`

Creates or retrieves a ChromaDB collection.

**Parameters:**
- `collection_name` (str): Name of the collection

**Returns:**
- ChromaDB collection object

**Example:**
```python
embedder = EmbeddingManager()
collection = embedder.create_collection("my_docs")
```

##### `embed_text(text: str) -> List[float]`

Generates embedding for a single text.

**Parameters:**
- `text` (str): Input text

**Returns:**
- List[float]: Embedding vector

**Example:**
```python
embedding = embedder.embed_text("What is AI?")
print(f"Embedding dimension: {len(embedding)}")
```

##### `embed_documents(chunks: List[Dict]) -> List[List[float]]`

Generates embeddings for multiple chunks.

**Parameters:**
- `chunks` (List[Dict]): List of chunk dictionaries

**Returns:**
- List[List[float]]: List of embedding vectors

##### `add_documents(chunks: List[Dict], collection_name: str = "documents") -> int`

Adds documents to the vector store.

**Parameters:**
- `chunks` (List[Dict]): Document chunks to add
- `collection_name` (str): Target collection name

**Returns:**
- int: Number of chunks added

**Example:**
```python
num_added = embedder.add_documents(chunks, "research_papers")
print(f"Added {num_added} chunks")
```

##### `query_similar(query: str, n_results: int = 5, collection_name: str = "documents") -> Dict`

Queries for similar documents.

**Parameters:**
- `query` (str): Search query
- `n_results` (int): Number of results to return
- `collection_name` (str): Collection to search

**Returns:**
- Dict with keys:
  - `documents` (List[List[str]]): Retrieved documents
  - `distances` (List[List[float]]): Distance scores
  - `metadatas` (List[List[Dict]]): Document metadata

**Example:**
```python
results = embedder.query_similar("What is machine learning?", n_results=3)
for doc in results['documents'][0]:
    print(doc)
```

##### `delete_collection(collection_name: str = "documents")`

Deletes a collection from the vector store.

##### `get_collection_count(collection_name: str = "documents") -> int`

Returns the number of documents in a collection.

---

## Hybrid Retriever

### `HybridRetriever`

Combines dense (vector) and sparse (BM25) search for improved retrieval.

**Location:** `src/retrieval/hybrid_retriever.py`

#### Constructor

```python
HybridRetriever(embedding_manager: EmbeddingManager, alpha: float = 0.5)
```

**Parameters:**
- `embedding_manager` (EmbeddingManager): Instance of EmbeddingManager
- `alpha` (float): Weight for dense search (0=sparse only, 1=dense only)

#### Methods

##### `index_documents_bm25(documents: List[str])`

Indexes documents for BM25 search.

**Parameters:**
- `documents` (List[str]): List of document texts

##### `bm25_search(query: str, top_k: int = 5) -> List[Tuple[int, float]]`

Performs BM25 keyword search.

**Parameters:**
- `query` (str): Search query
- `top_k` (int): Number of results

**Returns:**
- List[Tuple[int, float]]: List of (index, score) tuples

##### `dense_search(query: str, top_k: int = 5, collection_name: str = "documents") -> Dict`

Performs vector similarity search.

**Parameters:**
- `query` (str): Search query
- `top_k` (int): Number of results
- `collection_name` (str): Collection to search

**Returns:**
- Dict: Query results from EmbeddingManager

##### `hybrid_search(query: str, top_k: int = 5, collection_name: str = "documents") -> List[Dict]`

Performs hybrid search combining dense and sparse methods.

**Parameters:**
- `query` (str): Search query
- `top_k` (int): Number of results
- `collection_name` (str): Collection to search

**Returns:**
- List[Dict]: List of results with keys:
  - `text` (str): Document text
  - `score` (float): Hybrid relevance score
  - `metadata` (Dict): Document metadata

**Example:**
```python
retriever = HybridRetriever(embedder, alpha=0.6)
results = retriever.hybrid_search("machine learning types", top_k=5)
for result in results:
    print(f"Score: {result['score']:.3f} - {result['text'][:100]}")
```

##### `retrieve_context(query: str, top_k: int = 5, collection_name: str = "documents") -> str`

Retrieves and formats context for LLM prompts.

**Parameters:**
- `query` (str): Search query
- `top_k` (int): Number of chunks to retrieve
- `collection_name` (str): Collection to search

**Returns:**
- str: Formatted context string

**Example:**
```python
context = retriever.retrieve_context("What is RAG?", top_k=3)
```

---

## Conversation Memory

### `ConversationMemory`

Manages conversation history with different memory strategies.

**Location:** `src/memory/conversation_memory.py`

#### Constructor

```python
ConversationMemory(
    memory_type: str = "buffer",
    max_messages: int = 10,
    max_tokens: int = 2000
)
```

**Parameters:**
- `memory_type` (str): "buffer" or "summary"
- `max_messages` (int): Maximum messages to store
- `max_tokens` (int): Maximum token limit (for summary mode)

#### Methods

##### `add_message(role: str, content: str)`

Adds a message to conversation history.

**Parameters:**
- `role` (str): "user" or "assistant"
- `content` (str): Message content

**Example:**
```python
memory = ConversationMemory(memory_type="buffer", max_messages=10)
memory.add_message("user", "Hello!")
memory.add_message("assistant", "Hi! How can I help?")
```

##### `get_context() -> str`

Returns formatted conversation context.

**Returns:**
- str: Formatted conversation history

##### `get_messages() -> List[Dict]`

Returns all messages.

**Returns:**
- List[Dict]: List of message dictionaries

##### `get_last_n_messages(n: int) -> List[Dict]`

Returns the last N messages.

**Parameters:**
- `n` (int): Number of messages to retrieve

**Returns:**
- List[Dict]: Last N messages

##### `clear()`

Clears all conversation history.

##### `format_history_for_prompt(include_system: bool = False) -> str`

Formats history for inclusion in LLM prompts.

**Parameters:**
- `include_system` (bool): Whether to include system context

**Returns:**
- str: Formatted history string

---

## Context Window Manager

### `ContextWindowManager`

Manages context window size and token limits.

**Location:** `src/memory/conversation_memory.py`

#### Constructor

```python
ContextWindowManager(max_tokens: int = 4000, tokens_per_char: float = 0.25)
```

**Parameters:**
- `max_tokens` (int): Maximum tokens allowed
- `tokens_per_char` (float): Estimated tokens per character

#### Methods

##### `estimate_tokens(text: str) -> int`

Estimates token count for text.

**Parameters:**
- `text` (str): Input text

**Returns:**
- int: Estimated token count

##### `truncate_context(context: str, query: str, system_prompt: str = "") -> str`

Truncates context to fit within token limits.

**Parameters:**
- `context` (str): Context to truncate
- `query` (str): User query
- `system_prompt` (str): System prompt

**Returns:**
- str: Truncated context

##### `prepare_prompt(query: str, context: str, conversation_history: str = "", system_prompt: str = "") -> Dict[str, str]`

Prepares a complete prompt with all components.

**Parameters:**
- `query` (str): User query
- `context` (str): Retrieved context
- `conversation_history` (str): Conversation history
- `system_prompt` (str): System instructions

**Returns:**
- Dict with keys: system_prompt, context, query

**Example:**
```python
manager = ContextWindowManager(max_tokens=4000)
prompt_parts = manager.prepare_prompt(
    query="What is RAG?",
    context=retrieved_context,
    conversation_history=history
)
```

---

## Chatbot LLM

### `ChatbotLLM`

Interfaces with HuggingFace LLMs for response generation.

**Location:** `src/ui/chatbot.py`

#### Constructor

```python
ChatbotLLM(
    model_name: str = "HuggingFaceH4/zephyr-7b-beta",
    api_token: Optional[str] = None
)
```

**Parameters:**
- `model_name` (str): HuggingFace model identifier
- `api_token` (str, optional): HuggingFace API token

#### Methods

##### `generate_response(prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> str`

Generates a response from the LLM.

**Parameters:**
- `prompt` (str): Input prompt
- `max_tokens` (int): Maximum tokens to generate
- `temperature` (float): Sampling temperature (0.0-1.0)

**Returns:**
- str: Generated response

##### `create_rag_prompt(query: str, context: str, conversation_history: str = "") -> str`

Creates a RAG-formatted prompt.

**Parameters:**
- `query` (str): User question
- `context` (str): Retrieved context
- `conversation_history` (str): Previous conversation

**Returns:**
- str: Formatted prompt

##### `chat(query: str, context: str, conversation_history: str = "", max_tokens: int = 512, temperature: float = 0.7) -> str`

End-to-end chat method.

**Parameters:**
- `query` (str): User question
- `context` (str): Retrieved context
- `conversation_history` (str): Conversation history
- `max_tokens` (int): Maximum response tokens
- `temperature` (float): Sampling temperature

**Returns:**
- str: AI response

**Example:**
```python
chatbot = ChatbotLLM(
    model_name="HuggingFaceH4/zephyr-7b-beta",
    api_token="your_token"
)

response = chatbot.chat(
    query="What is machine learning?",
    context=retrieved_context,
    conversation_history=history,
    temperature=0.7
)
print(response)
```

---

## Usage Example: Complete Workflow

```python
from src.document_processor import DocumentLoader
from src.embedding import EmbeddingManager
from src.retrieval import HybridRetriever
from src.memory import ConversationMemory
from src.ui.chatbot import ChatbotLLM

loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
chunks = loader.process_document("document.pdf")

embedder = EmbeddingManager()
embedder.add_documents(chunks, "my_collection")

retriever = HybridRetriever(embedder, alpha=0.5)

memory = ConversationMemory(memory_type="buffer", max_messages=10)

chatbot = ChatbotLLM(model_name="HuggingFaceH4/zephyr-7b-beta")

query = "What is the main topic of the document?"

context = retriever.retrieve_context(query, top_k=5)
history = memory.format_history_for_prompt()

response = chatbot.chat(query, context, history)

memory.add_message("user", query)
memory.add_message("assistant", response)

print(response)
```

---

## Error Handling

All methods may raise exceptions. Wrap calls in try-except blocks:

```python
try:
    chunks = loader.process_document("document.pdf")
except ValueError as e:
    print(f"Unsupported format: {e}")
except Exception as e:
    print(f"Error processing document: {e}")
```

---

## Type Hints

All functions include type hints for better IDE support and type checking.

---

**Last Updated:** 2026-01-03
