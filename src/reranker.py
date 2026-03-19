"""
Reranker Module
Reranks retrieved documents based on relevance to query.
"""

from typing import List
from sentence_transformers import CrossEncoder
import numpy as np

class Reranker:
    def __init__(self, model_name='cross-encoder/ms-marco-MiniLM-L-6-v2'):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: List[str], top_k=3) -> List[str]:
        """
        Rerank documents using a cross-encoder scoring model.
        Uses cross-encoder/ms-marco by default for relevance.
        """
        if not documents:
            return []

        # Cross-encoder expects pairs [query, doc]
        query_doc_pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(query_doc_pairs, convert_to_numpy=True)

        sorted_indices = np.argsort(scores)[::-1]
        reranked_docs = [documents[i] for i in sorted_indices[:top_k]]

        return reranked_docs