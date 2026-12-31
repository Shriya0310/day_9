
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self):
        print("Loading cross-encoder reranker...")

        self.model = CrossEncoder(
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
        )

    def rerank(self, query, results, top_k=5):
        if not results:
            return []

        pairs = [
            (query, result["chunk"]["text"])
            for result in results
        ]

        scores = self.model.predict(pairs)

        reranked = []

        for result, score in zip(results, scores):
            reranked.append({
                "chunk": result["chunk"],
                "score": float(score)
            })

        reranked.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return reranked[:top_k]
