from typing import List, Dict
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import os


class EmbeddingManager:
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", 
                 persist_directory: str = "./data/vector_store"):
        self.model_name = model_name
        self.persist_directory = persist_directory
        self.embedding_model = SentenceTransformer(model_name)
        
        os.makedirs(persist_directory, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=persist_directory)
        
    def create_collection(self, collection_name: str = "documents"):
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            return self.collection
        except Exception as e:
            raise Exception(f"Error creating collection: {str(e)}")
    
    def embed_text(self, text: str) -> List[float]:
        embedding = self.embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()
    
    def embed_documents(self, chunks: List[Dict]) -> List[List[float]]:
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embedding_model.encode(texts, convert_to_tensor=False)
        return embeddings.tolist()
    
    def add_documents(self, chunks: List[Dict], collection_name: str = "documents"):
        self.create_collection(collection_name)
        
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embed_documents(chunks)
        
        ids = [f"doc_{i}" for i in range(len(chunks))]
        metadatas = [chunk.get('metadata', {}) for chunk in chunks]
        
        for key in metadatas[0].keys() if metadatas else []:
            for metadata in metadatas:
                if metadata.get(key) is not None and not isinstance(metadata[key], (str, int, float, bool)):
                    metadata[key] = str(metadata[key])
        
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        
        return len(chunks)
    
    def query_similar(self, query: str, n_results: int = 5, 
                     collection_name: str = "documents") -> Dict:
        try:
            self.create_collection(collection_name)
            query_embedding = self.embed_text(query)
            
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results
            )
            
            return results
        except Exception as e:
            raise Exception(f"Error querying documents: {str(e)}")
    
    def delete_collection(self, collection_name: str = "documents"):
        try:
            self.client.delete_collection(name=collection_name)
        except Exception as e:
            print(f"Collection doesn't exist or error deleting: {str(e)}")
    
    def get_collection_count(self, collection_name: str = "documents") -> int:
        try:
            self.create_collection(collection_name)
            return self.collection.count()
        except Exception as e:
            return 0
