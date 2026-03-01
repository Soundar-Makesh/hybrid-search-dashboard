from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple
import numpy as np


class VectorSearch:
    def __init__(self, documents: List[str], model_name: str = "all-MiniLM-L6-v2"):
        self.documents = documents
        self.model = SentenceTransformer(model_name)

        self.doc_embeddings = self.model.encode(
            documents,
            convert_to_numpy=True,
            show_progress_bar=True
        )

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float, str]]:
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True
        )

        similarities = cosine_similarity(
            query_embedding,
            self.doc_embeddings
        )[0]

        ranked_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            (idx, float(similarities[idx]), self.documents[idx])
            for idx in ranked_indices
        ]