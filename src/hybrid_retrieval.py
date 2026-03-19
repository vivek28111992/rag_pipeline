"""
Hybrid Retrieval Module
Combines dense semantic retrieval with sparse BM25-style retrieval.
"""

import math
import re
from collections import Counter
from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class HybridRetriever:
    def __init__(
        self,
        documents: List[str],
        embedding_model: str = "all-MiniLM-L6-v2",
        dense_weight: float = 0.5,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ):
        self.documents = documents
        self.dense_weight = dense_weight
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self.embedder = SentenceTransformer(embedding_model)
        self.index = None
        self.embeddings = np.array([])

        self.doc_tokens: List[List[str]] = []
        self.doc_term_freqs: List[Counter[str]] = []
        self.doc_lengths: List[int] = []
        self.inverse_document_frequency: Dict[str, float] = {}
        self.postings: Dict[str, List[int]] = {}
        self.avg_doc_length = 0.0

        if len(self.documents) == 0:
            return

        self._build_dense_index()
        self._build_sparse_index()

    def _build_dense_index(self) -> None:
        self.embeddings = self.embedder.encode(
            self.documents,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        # Normalize embeddings for cosine similarity.
        faiss.normalize_L2(self.embeddings)

        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def _build_sparse_index(self) -> None:
        doc_frequency: Counter[str] = Counter()

        for doc in self.documents:
            tokens = self._tokenize(doc)
            term_freqs = Counter(tokens)

            self.doc_tokens.append(tokens)
            self.doc_term_freqs.append(term_freqs)
            self.doc_lengths.append(len(tokens))

            for token in term_freqs:
                doc_frequency[token] += 1

        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)

        for token, frequency in doc_frequency.items():
            self.inverse_document_frequency[token] = math.log(
                1 + (len(self.documents) - frequency + 0.5) / (frequency + 0.5)
            )

        self.postings = {token: [] for token in doc_frequency}
        for doc_id, term_freqs in enumerate(self.doc_term_freqs):
            for token in term_freqs:
                self.postings[token].append(doc_id)

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _dense_scores(self, query: str, limit: int) -> Dict[int, float]:
        if self.index is None:
            return {}

        query_emb = self.embedder.encode([query], convert_to_numpy=True, show_progress_bar=False)
        faiss.normalize_L2(query_emb)
        scores, indices = self.index.search(query_emb, limit)

        dense_scores: Dict[int, float] = {}
        for score, index in zip(scores[0], indices[0]):
            if 0 <= index < len(self.documents):
                dense_scores[int(index)] = float(score)
        return dense_scores

    def _sparse_scores(self, query: str) -> Dict[int, float]:
        query_terms = self._tokenize(query)
        if not query_terms or self.avg_doc_length == 0:
            return {}

        sparse_scores: Dict[int, float] = {}
        candidate_doc_ids = set()
        for term in query_terms:
            candidate_doc_ids.update(self.postings.get(term, []))

        for doc_id in candidate_doc_ids:
            doc_length = self.doc_lengths[doc_id]
            term_freqs = self.doc_term_freqs[doc_id]
            score = 0.0

            for term in query_terms:
                term_frequency = term_freqs.get(term, 0)
                if term_frequency == 0:
                    continue

                idf = self.inverse_document_frequency.get(term, 0.0)
                numerator = term_frequency * (self.bm25_k1 + 1)
                denominator = term_frequency + self.bm25_k1 * (
                    1 - self.bm25_b + self.bm25_b * (doc_length / self.avg_doc_length)
                )
                score += idf * (numerator / denominator)

            if score > 0:
                sparse_scores[doc_id] = score

        return sparse_scores

    def _normalize_scores(self, scores: Dict[int, float], candidate_ids: List[int]) -> Dict[int, float]:
        if not candidate_ids:
            return {}

        values = [scores.get(doc_id, 0.0) for doc_id in candidate_ids]
        min_score = min(values)
        max_score = max(values)

        if math.isclose(max_score, min_score):
            return {doc_id: (1.0 if scores.get(doc_id, 0.0) > 0 else 0.0) for doc_id in candidate_ids}

        return {
            doc_id: (scores.get(doc_id, 0.0) - min_score) / (max_score - min_score)
            for doc_id in candidate_ids
        }

    def retrieve(self, query: str, k: int = 5) -> List[str]:
        """
        Retrieve top-k documents by blending dense and sparse relevance scores.
        """
        if self.index is None or len(self.documents) == 0:
            return []

        candidate_limit = min(max(k * 3, k), len(self.documents))
        dense_scores = self._dense_scores(query, candidate_limit)
        sparse_scores = self._sparse_scores(query)

        top_sparse_ids = sorted(sparse_scores, key=sparse_scores.get, reverse=True)[:candidate_limit]
        candidate_ids = sorted(set(dense_scores) | set(top_sparse_ids))

        if not candidate_ids:
            return []

        normalized_dense = self._normalize_scores(dense_scores, candidate_ids)
        normalized_sparse = self._normalize_scores(sparse_scores, candidate_ids)

        fused_scores = []
        for doc_id in candidate_ids:
            fused_score = (
                self.dense_weight * normalized_dense.get(doc_id, 0.0)
                + (1 - self.dense_weight) * normalized_sparse.get(doc_id, 0.0)
            )
            fused_scores.append((doc_id, fused_score))

        fused_scores.sort(
            key=lambda item: (
                item[1],
                normalized_sparse.get(item[0], 0.0),
                normalized_dense.get(item[0], 0.0),
            ),
            reverse=True,
        )

        return [self.documents[doc_id] for doc_id, _ in fused_scores[:k]]
