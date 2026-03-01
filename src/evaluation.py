from typing import List, Dict


def recall_at_k(
    retrieved_ids: List[int],
    relevant_ids: List[int],
    k: int
) -> float:
    retrieved_at_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)

    hits = sum(1 for doc_id in retrieved_at_k if doc_id in relevant_set)

    return hits / len(relevant_set) if relevant_set else 0.0


def average_precision(
    retrieved_ids: List[int],
    relevant_ids: List[int]
) -> float:
    relevant_set = set(relevant_ids)
    score = 0.0
    hits = 0

    for i, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            hits += 1
            score += hits / i

    return score / len(relevant_set) if relevant_set else 0.0


def mean_average_precision(
    all_retrieved: Dict[str, List[int]],
    ground_truth: Dict[str, List[int]]
) -> float:
    scores = []

    for query_id in all_retrieved:
        ap = average_precision(
            all_retrieved[query_id],
            ground_truth.get(query_id, [])
        )
        scores.append(ap)

    return sum(scores) / len(scores) if scores else 0.0