import json
from src.bm25_search import BM25Search
from src.vector_search import VectorSearch
from src.hybrid_search import HybridSearch
from src.evaluation import mean_average_precision

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

documents_raw = load_json("data/documents.json")  
documents = [doc["text"] for doc in documents_raw]  

queries_data = load_json("data/queries.json")  
ground_truth = load_json("data/ground_truth.json")  

bm25_search = BM25Search(documents)
vector_search = VectorSearch(documents)
hybrid_search = HybridSearch(documents, alpha=0.5)

bm25_results = {}
vector_results = {}
hybrid_results = {}

top_k = 5

for query in queries_data:
    qid = str(query["id"])
    qtext = query["text"]

    bm25_hits = bm25_search.search(qtext, top_k=top_k)
    bm25_results[qid] = [idx for idx, score, doc in bm25_hits]

    vector_hits = vector_search.search(qtext, top_k=top_k)
    vector_results[qid] = [idx for idx, score, doc in vector_hits]

    hybrid_hits = hybrid_search.search(qtext, top_k=top_k)
    hybrid_results[qid] = [idx for idx, score, doc in hybrid_hits]

    print(f"\nQuery {qid}: {qtext}")
    print("BM25 top docs:", bm25_results[qid])
    print("Vector top docs:", vector_results[qid])
    print("Hybrid top docs:", hybrid_results[qid])

bm25_map = mean_average_precision(bm25_results, ground_truth)
vector_map = mean_average_precision(vector_results, ground_truth)
hybrid_map = mean_average_precision(hybrid_results, ground_truth)

print("\n===== RESULTS =====")
print(f"BM25 MAP:   {bm25_map:.4f}")
print(f"Vector MAP: {vector_map:.4f}")
print(f"Hybrid MAP: {hybrid_map:.4f}")