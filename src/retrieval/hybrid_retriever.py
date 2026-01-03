from typing import List, Dict, Tuple
from rank_bm25 import BM25Okapi
import numpy as np


class HybridRetriever:
    
    def __init__(self, embedding_manager, alpha: float = 0.5):
        self.embedding_manager = embedding_manager
        self.alpha = alpha
        self.bm25 = None
        self.documents = []
        self.tokenized_docs = []
    
    def index_documents_bm25(self, documents: List[str]):
        self.documents = documents
        self.tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)
    
    def bm25_search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        if self.bm25 is None:
            return []
        
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = [(idx, scores[idx]) for idx in top_indices]
        
        return results
    
    def dense_search(self, query: str, top_k: int = 5, 
                    collection_name: str = "documents") -> Dict:
        return self.embedding_manager.query_similar(
            query=query,
            n_results=top_k,
            collection_name=collection_name
        )
    
    def normalize_scores(self, scores: List[float]) -> List[float]:
        if not scores or max(scores) == 0:
            return scores
        max_score = max(scores)
        min_score = min(scores)
        if max_score == min_score:
            return [1.0] * len(scores)
        return [(s - min_score) / (max_score - min_score) for s in scores]
    
    def hybrid_search(self, query: str, top_k: int = 5, 
                     collection_name: str = "documents") -> List[Dict]:
        dense_results = self.dense_search(query, top_k=top_k * 2, 
                                         collection_name=collection_name)
        
        if not dense_results.get('documents') or not dense_results['documents'][0]:
            return []
        
        documents = dense_results['documents'][0]
        dense_distances = dense_results['distances'][0]
        metadatas = dense_results.get('metadatas', [[]])[0]
        
        if self.bm25 is None or len(self.documents) == 0:
            self.index_documents_bm25(documents)
        
        dense_scores = self.normalize_scores([1 / (1 + d) for d in dense_distances])
        
        bm25_results = self.bm25_search(query, top_k=len(documents))
        bm25_score_dict = {idx: score for idx, score in bm25_results}
        bm25_scores = [bm25_score_dict.get(i, 0) for i in range(len(documents))]
        bm25_scores = self.normalize_scores(bm25_scores)
        
        hybrid_scores = [
            self.alpha * d_score + (1 - self.alpha) * b_score
            for d_score, b_score in zip(dense_scores, bm25_scores)
        ]
        
        ranked_indices = np.argsort(hybrid_scores)[::-1][:top_k]
        
        results = []
        for idx in ranked_indices:
            results.append({
                'text': documents[idx],
                'score': hybrid_scores[idx],
                'metadata': metadatas[idx] if idx < len(metadatas) else {}
            })
        
        return results
    
    def retrieve_context(self, query: str, top_k: int = 5, 
                        collection_name: str = "documents") -> str:
        results = self.hybrid_search(query, top_k=top_k, 
                                    collection_name=collection_name)
        
        context_parts = []
        for i, result in enumerate(results):
            context_parts.append(f"[Document {i+1}]\n{result['text']}")
        
        return "\n\n".join(context_parts)
