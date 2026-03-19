"""
Semantic Cache Module
Caches responses by semantic similarity with FAISS on disk.
"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import Dict, Any, Optional
import os
import pickle
import faiss

class SemanticCache:
    def __init__(
        self,
        threshold=0.95,
        model_name='all-MiniLM-L6-v2',
        index_path='semantic_cache.index',
        meta_path='semantic_cache_meta.pkl',
    ):
        self.model = SentenceTransformer(model_name)
        self.threshold = threshold
        self.index_path = index_path
        self.meta_path = meta_path

        self.metadata: Dict[int, Dict[str, Any]] = {}
        self.index: Optional[faiss.IndexFlatIP] = None
        self.dimension = None

        self._load_cache()

    def _get_embedding(self, text: str) -> np.ndarray:
        emb = self.model.encode(text, convert_to_numpy=True)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        return emb.astype('float32')

    def _load_cache(self):
        if os.path.exists(self.meta_path):
            with open(self.meta_path, 'rb') as f:
                self.metadata = pickle.load(f)
        else:
            self.metadata = {}

        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
            self.dimension = self.index.d
        else:
            self.index = None
            self.dimension = None

    def _save_cache(self):
        with open(self.meta_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)

    def _add_point(self, embedding: np.ndarray, query: str, response: Any, metadata: Optional[Dict[str, Any]] = None):
        if self.index is None:
            self.dimension = embedding.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)

        faiss.normalize_L2(embedding)
        self.index.add(embedding)

        idx = int(self.index.ntotal) - 1
        self.metadata[idx] = {
            'query': query,
            'response': response,
            'metadata': metadata or {},
        }

        self._save_cache()

    def check_cache(self, query: str) -> Any:
        if self.index is None or self.index.ntotal == 0:
            return None

        query_emb = self._get_embedding(query)
        faiss.normalize_L2(query_emb)

        D, I = self.index.search(query_emb, 1)
        if I.shape[1] == 0:
            return None

        score = float(D[0, 0])
        idx = int(I[0, 0])

        if score >= self.threshold and idx in self.metadata:
            entry = self.metadata[idx]
            cached = entry['response']
            # If response is already final format, return directly. Otherwise wrap it.
            if isinstance(cached, dict) and 'answer' in cached:
                return cached
            return {
                'answer': cached,
                'metadata': entry['metadata'],
                'similarity': score,
            }

        return None

    def add_to_cache(self, query: str, response: Any, metadata: Optional[Dict[str, Any]] = None):
        emb = self._get_embedding(query)
        self._add_point(emb, query, response, metadata)
