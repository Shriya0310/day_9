
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util


def tokenize(text):
    """Tokenize English and Tamil text."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


class BM25Search:
    def __init__(self, chunks):
        self.chunks = chunks
        tokenized_chunks = [
            tokenize(chunk["text"]) for chunk in chunks
        ]
        self.bm25 = BM25Okapi(tokenized_chunks)

    def search(self, query, top_k=20):
        query_tokens = tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [
            {
                "chunk": self.chunks[index],
                "score": float(score)
            }
            for index, score in ranked[:top_k]
        ]


class DenseSearch:
    def __init__(self, chunks):
        self.chunks = chunks

        print("Loading multilingual embedding model...")
        self.model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

        print("Creating document embeddings...")
        texts = [chunk["text"] for chunk in chunks]

        self.embeddings = self.model.encode(
            texts,
            convert_to_tensor=True,
            show_progress_bar=True
        )

    def search(self, query, top_k=20):
        query_embedding = self.model.encode(
            query,
            convert_to_tensor=True
        )

        scores = util.cos_sim(
            query_embedding,
            self.embeddings
        )[0]

        top_results = scores.topk(
            k=min(top_k, len(self.chunks))
        )

        return [
            {
                "chunk": self.chunks[index],
                "score": float(score)
            }
            for score, index in zip(
                top_results.values,
                top_results.indices
            )
        ]
