# Hybrid E-Commerce Search Engine & Real-Model IR Benchmark

Production-oriented hybrid retrieval service and statistically tested Information Retrieval (IR) evaluation harness combining **SKU-aware BM25**, **real ONNX neural dense embeddings (`BAAI/bge-small-en-v1.5`)**, **rank-only Reciprocal Rank Fusion (RRF)**, and **real ONNX Cross-Encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`)**.

Built to replace synthetic/mocked retrieval demos with verifiable, reproducible evaluation across four distinct commercial search failure modes: exact SKU lookups, problem-driven semantic intent, multi-constraint technical specifications, and colloquial/synonym queries.

## Architecture

```mermaid
flowchart LR
    Q[Query Request] --> API[FastAPI /v1/search]
    API --> BM25[BM25Okapi<br/>SKU-Aware Tokenizer]
    API --> VEC[ONNX Bi-Encoder<br/>BAAI/bge-small-en-v1.5<br/>384-dim Cosine]
    BM25 -->|Top-50 lexical| RRF[Reciprocal Rank Fusion<br/>k = 60, rank-only]
    VEC -->|Top-50 dense| RRF
    RRF -->|mode=hybrid<br/>~9.2 ms p50| OUT[Ranked JSON Hits]
    RRF -->|Top-25 candidates<br/>mode=hybrid_rerank| CE[ONNX Cross-Encoder<br/>ms-marco-MiniLM-L-6-v2]
    CE --> OUT
    PG[(PostgreSQL 16 + pgvector<br/>GIN tsvector + HNSW index<br/>sql/001_pgvector.sql)] -. production storage schema .- API
```

## Real-Model Benchmark Results (CPU ONNX, Zero Mocks)

Measured locally via `.venv\Scripts\python.exe benchmarks\run_benchmark.py` (`benchmarks/results.json` & `benchmarks/RESULTS.md`) on **320 industrial & technical hardware SKUs** across 8 domains (with sibling hard negatives differing by voltage, wattage, port count, IP rating, or polarity) and **60 graded relevance `qrels` queries** (`15` per category, grades `1` and `2`).

### Overall Quality & Latency (`n = 60` Queries)

| Retrieval Mode | NDCG@10 | MRR@10 | Recall@10 | P@3 | p50 Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` (SKU-aware lexical) | 0.9125 | 0.9563 | 0.9133 | 0.5722 | 0.55 | 0.82 |
| `vector` (`bge-small-en-v1.5`) | 0.8676 | 0.8936 | 0.9175 | 0.5611 | 9.23 | 48.31 |
| `hybrid` (BM25 + Vector RRF) | 0.9278 | 0.9576 | 0.9278 | 0.5944 | **9.22** | **10.79** |
| `hybrid_rerank` (RRF top-25 + MiniLM-L-6) | **0.9587** | **1.0000** | **0.9411** | **0.6056** | 1128.14 | 1305.97 |

### Breakdown by Query Category (`NDCG@10`, 15 Queries Each)

| Category | BM25 | Vector (`bge-small`) | Hybrid (RRF) | Hybrid + Rerank |
|---|---:|---:|---:|---:|
| `exact_sku_code` | 0.9854 | 0.8913 | 0.9854 | 0.9809 |
| `semantic_intent` | 0.7783 | 0.7447 | 0.8226 | **0.9158** |
| `attribute_spec` | 0.9698 | 0.9864 | **0.9896** | 0.9833 |
| `ambiguous_synonym` | 0.9162 | 0.8480 | 0.9135 | **0.9546** |

### Statistical Significance (Two-Sided Paired t-Test, `n = 60`)

| Comparison | Metric | Mean Delta | t-statistic | p-value |
|---|---|---:|---:|---:|
| `hybrid` vs `vector` | NDCG@10 | +0.0602 | 3.2350 | `0.001995` |
| `hybrid_rerank` vs `bm25` | NDCG@10 | +0.0462 | 2.4589 | `0.016888` |
| `hybrid_rerank` vs `vector` | NDCG@10 | +0.0911 | 3.5246 | `0.000827` |
| `hybrid_rerank` vs `vector` | MRR@10 | +0.1064 | 3.2829 | `0.001730` |

## Key Engineering Takeaways & Trade-Offs

1. **Why pure vector search fails on technical catalogs:** On `exact_sku_code`, `bge-small-en-v1.5` drops to `0.8913` NDCG@10 (`MRR 0.9000`) because sibling SKUs (`DRP-24V240W-S1` vs `DRP-24V120W-S1`) collapse into near-identical embedding regions. Adding SKU-aware BM25 via rank-only RRF restores exact-code precision (`0.9854`).
2. **Why cross-encoder reranking is essential for problem-driven intent:** On `semantic_intent` queries with low lexical overlap, BM25 scores `0.7783` and bi-encoder vector scores `0.7447`; RRF + Cross-Encoder lifts `semantic_intent` NDCG@10 to **`0.9158`** (`+13.75` points over BM25) and raises overall MRR@10 to `1.0000`.
3. **Explicit CPU latency trade-off:** Single-stage `hybrid` (RRF) stays at **`9.22 ms` p50 / `10.79 ms` p95** while outperforming both individual baselines. Reranking 25 candidates on CPU with `ms-marco-MiniLM-L-6-v2` adds ~1.1s latency. In production latency-sensitive deployments, exact-SKU fast-path bypass, shrinking the rerank pool (e.g. top-10), or GPU/quantized batching keeps p95 inside SLA budgets.
4. **Honest scope boundaries:** Evaluation runs in-memory on 320 catalog products and 60 curated queries on CPU ONNX Runtime; `sql/001_pgvector.sql` and `docker-compose.yml` provide the matching PostgreSQL 16 GIN `tsvector` + `pgvector` HNSW schema for scaling candidate generation to larger catalogs.

## Quick Start

```powershell
# Create environment and install dependencies
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -e . pytest httpx

# Run unit tests, FastAPI HTTP tests, and retrieval eval regression gate
.venv\Scripts\python.exe -m pytest -v

# Re-run full real-model benchmark (writes benchmarks/results.json & benchmarks/RESULTS.md)
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe benchmarks\run_benchmark.py

# Start FastAPI server locally
.venv\Scripts\python.exe -m uvicorn hybrid_search.api:app --host 127.0.0.1 --port 8000
```

## API Endpoints

- `GET /health` — liveness probe (`{"status": "ok"}`)
- `GET /v1/stats` — catalog size, category breakdown, active ONNX models, embedding dimensions
- `POST /v1/search` — search with `mode` (`bm25` | `vector` | `hybrid` | `hybrid_rerank`), `top_k`, optional `category` filter, `rerank_candidates`, and `rrf_k`

## Project Layout

- `src/hybrid_search/dataset.py` — 320-product catalog + 60 graded `qrels` generator and validator (`data/catalog.json`, `data/qrels.json`)
- `src/hybrid_search/bm25.py` — SKU-preserving technical tokenizer and `BM25Okapi` retriever
- `src/hybrid_search/neural.py` — real `fastembed` ONNX bi-encoder (`bge-small-en-v1.5`) and cross-encoder (`ms-marco-MiniLM-L-6-v2`)
- `src/hybrid_search/engine.py` — rank-only RRF fusion and four-mode retrieval orchestration
- `src/hybrid_search/metrics.py` — graded `NDCG@k`, `MRR@k`, `Recall@k`, `P@k`, percentiles, and `scipy.stats.ttest_rel`
- `src/hybrid_search/api.py` — FastAPI HTTP interface with Pydantic validation and strict CORS allowlist
- `sql/001_pgvector.sql` — PostgreSQL 16 + `pgvector` HNSW + weighted `tsvector` schema
- `benchmarks/run_benchmark.py` — reproducible evaluation runner producing `results.json` and `RESULTS.md`
- `tests/test_hybrid_search.py` — unit, API, and CI eval regression gate suite
