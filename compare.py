
import json

from retrieval.search import BM25Search, DenseSearch
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import Reranker


with open("heading_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open("questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

bm25 = BM25Search(chunks)
dense = DenseSearch(chunks)
reranker = Reranker()

results = {
    "BM25": [],
    "Hybrid": [],
    "Hybrid + Reranking": []
}

for number, question in enumerate(questions, start=1):
    print(f"\nQuestion {number}/10: {question}")

    bm25_results = bm25.search(question, top_k=5)
    dense_results = dense.search(question, top_k=20)

    hybrid_results = reciprocal_rank_fusion(
        bm25.search(question, top_k=20),
        dense_results,
        top_k=5
    )

    reranked_results = reranker.rerank(
        question,
        hybrid_results,
        top_k=5
    )

    for name, retrieved in [
        ("BM25", bm25_results),
        ("Hybrid", hybrid_results),
        ("Hybrid + Reranking", reranked_results)
    ]:
        print(f"\n{name}:")
        for i, result in enumerate(retrieved, start=1):
            chunk = result["chunk"]
            print(
                f"{i}. {chunk['metadata']['source']} | "
                f"Page {chunk['metadata']['page']}"
            )
            print(chunk["text"][:180].replace("\n", " "))

        answer = input("Is at least one result relevant? (y/n): ")
        results[name].append(answer.strip().lower() == "y")

summary = {}

for name, answers in results.items():
    hits = sum(answers)
    summary[name] = {
        "hits": hits,
        "total": len(questions),
        "hit_rate": round(hits / len(questions) * 100, 2)
    }

with open("benchmark_results.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4)

print("\n===== BENCHMARK SUMMARY =====")
for name, data in summary.items():
    print(f"{name}: {data['hits']}/10 ({data['hit_rate']}%)")

print("\nSaved benchmark_results.json")
