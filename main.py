
import json

from retrieval.search import BM25Search, DenseSearch
from retrieval.hybrid import reciprocal_rank_fusion
from retrieval.reranker import Reranker


with open("heading_chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

with open("questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

print("Total chunks:", len(chunks))
print("Total questions:", len(questions))

bm25 = BM25Search(chunks)
dense = DenseSearch(chunks)
reranker = Reranker()

all_results = []

for number, question in enumerate(questions, start=1):
    print(f"Processing question {number}/10...")

    bm25_results = bm25.search(question, top_k=20)
    dense_results = dense.search(question, top_k=20)

    hybrid_results = reciprocal_rank_fusion(
        bm25_results,
        dense_results,
        top_k=10
    )

    final_results = reranker.rerank(
        question,
        hybrid_results,
        top_k=5
    )

    all_results.append({
        "question": question,
        "results": [
            {
                "source": result["chunk"]["metadata"]["source"],
                "page": result["chunk"]["metadata"]["page"],
                "score": result["score"],
                "text": result["chunk"]["text"]
            }
            for result in final_results
        ]
    })

with open("retrieval_results.json", "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=4, ensure_ascii=False)

print("\nCompleted! Results saved to retrieval_results.json")
