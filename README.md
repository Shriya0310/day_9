
# Day 9 – Better Retrieval

## Overview
Implemented an improved document retrieval pipeline using BM25, multilingual dense search, hybrid search, and cross-encoder reranking.

## Features
- BM25 keyword retrieval
- Multilingual dense retrieval for Tamil and English queries
- Hybrid search using Reciprocal Rank Fusion
- Cross-encoder reranking
- Retrieval benchmark using 10 mixed-language queries

## Run
```bash
pip install -r requirements.txt
python main.py
python compare.py
```

## Output
- `retrieval_results.json`
- `benchmark_results.json`
- `benchmark.md`
