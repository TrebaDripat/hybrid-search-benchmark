# Hybrid Search Real-Model Benchmark Results

- **Run timestamp (UTC):** `2026-12-17T17:36:11.954838+00:00`
- **Hardware / Runtime:** `CPU (ONNX Runtime)` on Python `3.13.7`
- **Bi-Encoder:** `BAAI/bge-small-en-v1.5` (`384` dims, ONNX Runtime)
- **Cross-Encoder Reranker:** `Xenova/ms-marco-MiniLM-L-6-v2` (top-`25` RRF pool, `rrf_k=60`)
- **Dataset:** `320` industrial & hardware SKUs across 8 domains; `60` graded relevance queries (`15` per category)

## Overall Quality & Latency (60 Queries)

| Retrieval Mode | NDCG@10 | MRR@10 | Recall@10 | P@3 | p50 Latency (ms) | p95 Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `bm25` | **0.9125** | 0.9563 | 0.9133 | 0.5722 | 0.55 | 0.82 |
| `vector` | **0.8676** | 0.8936 | 0.9175 | 0.5611 | 9.23 | 48.31 |
| `hybrid` | **0.9278** | 0.9576 | 0.9278 | 0.5944 | 9.22 | 10.79 |
| `hybrid_rerank` | **0.9587** | 1.0000 | 0.9411 | 0.6056 | 1128.14 | 1305.97 |

## Breakdown by Query Category (NDCG@10)

| Category (15 queries each) | BM25 | Vector (`bge-small`) | Hybrid (RRF) | Hybrid + Rerank |
|---|---:|---:|---:|---:|
| `exact_sku_code` | 0.9854 | 0.8913 | 0.9854 | **0.9809** |
| `semantic_intent` | 0.7783 | 0.7447 | 0.8226 | **0.9158** |
| `attribute_spec` | 0.9698 | 0.9864 | 0.9896 | **0.9833** |
| `ambiguous_synonym` | 0.9162 | 0.8480 | 0.9135 | **0.9546** |

## Paired Two-Sided t-Tests (Per-Query Distribution, n=60)

| Comparison | Metric | Mean Delta | t-statistic | p-value |
|---|---|---:|---:|---:|
| `hybrid` vs `bm25` | NDCG@10 | +0.0153 | 1.2545 | `0.214614` |
| `hybrid` vs `vector` | NDCG@10 | +0.0602 | 3.2350 | `0.001995` |
| `hybrid_rerank` vs `bm25` | NDCG@10 | +0.0462 | 2.4589 | `0.016888` |
| `hybrid_rerank` vs `vector` | NDCG@10 | +0.0911 | 3.5246 | `0.000827` |
| `hybrid_rerank` vs `hybrid` | NDCG@10 | +0.0309 | 1.8523 | `0.068981` |
| `hybrid_rerank` vs `bm25` | MRR@10 | +0.0437 | 1.9887 | `0.051381` |
| `hybrid_rerank` vs `vector` | MRR@10 | +0.1064 | 3.2829 | `0.001730` |

## Honest Scope & Latency Trade-Off Notes

- All vectors and reranker scores are generated locally by real ONNX models (`fastembed`); zero synthetic or mocked scores are used.
- Catalog size is 320 structured technical products with sibling hard negatives and 60 graded relevance queries (`qrels`). Absolute latency scales with candidate pool size (`rerank_candidates=25`), not total corpus size, when backed by PostgreSQL GIN FTS + `pgvector` HNSW (`sql/001_pgvector.sql`).
- Cross-encoder reranking introduces measurable CPU latency overhead relative to BM25 and single-stage RRF; in latency-critical paths, `hybrid` (RRF without rerank) provides a fast low-latency fallback.
