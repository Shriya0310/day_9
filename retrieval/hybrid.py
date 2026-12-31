
from collections import defaultdict


def reciprocal_rank_fusion(
    bm25_results,
    dense_results,
    k=60,
    top_k=10
):
    scores = defaultdict(float)
    chunk_lookup = {}

    # BM25 ranking
    for rank, result in enumerate(bm25_results, start=1):
        chunk = result["chunk"]
        chunk_id = (
            chunk["metadata"]["source"],
            chunk["metadata"]["page"],
            chunk["text"]
        )

        scores[chunk_id] += 1 / (k + rank)
        chunk_lookup[chunk_id] = chunk

    # Dense search ranking
    for rank, result in enumerate(dense_results, start=1):
        chunk = result["chunk"]
        chunk_id = (
            chunk["metadata"]["source"],
            chunk["metadata"]["page"],
            chunk["text"]
        )

        scores[chunk_id] += 1 / (k + rank)
        chunk_lookup[chunk_id] = chunk

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        {
            "chunk": chunk_lookup[chunk_id],
            "score": score
        }
        for chunk_id, score in ranked[:top_k]
    ]
