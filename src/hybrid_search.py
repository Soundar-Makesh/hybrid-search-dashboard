from typing import List, Tuple
import numpy as np

from src.bm25_search import BM25Search, simple_tokenizer
from src.vector_search import VectorSearch


class HybridSearch:
    def __init__(self, documents: List[str], alpha: float = 0.5):
        self.documents = documents
        self.alpha = alpha
        self.bm25 = BM25Search(documents)
        self.vector = VectorSearch(documents)

    def _normalize(self, scores: np.ndarray) -> np.ndarray:
        if scores.max() == scores.min():
            return np.zeros_like(scores)
        return (scores - scores.min()) / (scores.max() - scores.min())

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float, str]]:
        tokenized_query = simple_tokenizer(query)
        bm25_scores = self.bm25.bm25.get_scores(tokenized_query)

        query_embedding = self.vector.model.encode(
            [query],
            convert_to_numpy=True
        )

        vector_scores = (
            self.vector.doc_embeddings @ query_embedding.T
        ).flatten()

        bm25_norm = self._normalize(np.array(bm25_scores))
        vector_norm = self._normalize(vector_scores)

        hybrid_scores = (
            (1 - self.alpha) * bm25_norm +
            self.alpha * vector_norm
        )

        ranked_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        return [
            (idx, float(hybrid_scores[idx]), self.documents[idx])
            for idx in ranked_indices
        ]