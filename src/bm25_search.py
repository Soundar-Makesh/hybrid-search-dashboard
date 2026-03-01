from rank_bm25 import BM25Okapi
from typing import List, Tuple
import json
import re


def simple_tokenizer(text: str) -> List[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()


class BM25Search:
    def __init__(self, documents: List[str]):
        self.documents = documents
        self.tokenized_corpus = [simple_tokenizer(doc) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float, str]]:
        tokenized_query = simple_tokenizer(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = [
            (idx, scores[idx], self.documents[idx])
            for idx in ranked_indices
        ]

        return results


def load_documents_from_json(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return [item["text"] for item in data]


if __name__ == "__main__":

    docs = [
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning is based on neural networks.",
        "BM25 is a ranking function used in search engines.",
        "Transformers are powerful models for NLP."
    ]

    bm25_search = BM25Search(docs)

    query = "search ranking function"

    results = bm25_search.search(query, top_k=3)

    print("\nTop Results:\n")
    for idx, score, doc in results:
        print(f"Doc ID: {idx}")
        print(f"Score: {score:.4f}")
        print(f"Text: {doc}")
        print("-" * 50)