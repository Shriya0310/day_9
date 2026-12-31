
# Day 9 – Better Retrieval Benchmark

## Dataset
- Documents: 3 equipment manuals
- Chunk source: Day 8 heading-based chunks
- Test queries: 10 (Tamil and English)

## Retrieval Methods

1. BM25 – Keyword-based retrieval.
2. Hybrid Search – Combines BM25 and multilingual dense search using Reciprocal Rank Fusion (RRF).
3. Hybrid Search + Reranking – Reorders hybrid results using a cross-encoder.

## Benchmark Results

See `benchmark_results.json` for the measured hit rates.

| Retrieval Method | Relevant Queries | Hit Rate |
|---|---:|---:|
| BM25 | [Add hits]/10 | [Add %] |
| Hybrid Search | [Add hits]/10 | [Add %] |
| Hybrid + Reranking | [Add hits]/10 | [Add %] |

## Observations
- BM25 retrieves results based on keyword overlap.
- Dense search helps retrieve semantically similar content across languages.
- Hybrid search combines keyword and semantic retrieval.
- Reranking reorders retrieved chunks based on query-document relevance.

## Conclusion
Implemented and evaluated BM25, hybrid retrieval using Reciprocal Rank Fusion, and cross-encoder reranking using the same 10 Tamil and English queries.
