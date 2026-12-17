from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from hybrid_search.dataset import save_dataset
from hybrid_search.engine import HybridSearchEngine
from hybrid_search.metrics import (
    mrr_at_k,
    ndcg_at_k,
    paired_ttest,
    percentile,
    precision_at_k,
    recall_at_k,
)
from hybrid_search.models import CategoryMetrics, ModeBenchmarkResult, SearchMode

MODES: tuple[SearchMode, ...] = ("bm25", "vector", "hybrid", "hybrid_rerank")
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks"


def run_evaluation() -> dict:
    products, qrels = save_dataset()
    t_init_start = time.perf_counter()
    engine = HybridSearchEngine(products=products, load_neural=True)
    init_seconds = round(time.perf_counter() - t_init_start, 2)

    # Warm up ONNX execution sessions once so query latency reflects steady-state CPU inference
    for warmup_mode in MODES:
        engine.search("24V 240W DIN rail power supply", mode=warmup_mode, top_k=10)

    per_mode_results: dict[str, ModeBenchmarkResult] = {}
    per_mode_ndcg_series: dict[str, list[float]] = {}
    per_mode_mrr_series: dict[str, list[float]] = {}
    query_examples: list[dict] = []

    for mode in MODES:
        ndcg_all: list[float] = []
        mrr_all: list[float] = []
        rec_all: list[float] = []
        p3_all: list[float] = []
        lat_all: list[float] = []

        cat_buckets: dict[str, dict[str, list[float]]] = {}

        for q in qrels:
            resp = engine.search(q.query, mode=mode, top_k=10, rerank_candidates=25, rrf_k=60)
            ranked_skus = [h.sku for h in resp.hits]

            n10 = ndcg_at_k(ranked_skus, q.relevance, k=10)
            m10 = mrr_at_k(ranked_skus, q.relevance, k=10)
            r10 = recall_at_k(ranked_skus, q.relevance, k=10)
            p3 = precision_at_k(ranked_skus, q.relevance, k=3)
            lat = resp.latency_ms

            ndcg_all.append(n10)
            mrr_all.append(m10)
            rec_all.append(r10)
            p3_all.append(p3)
            lat_all.append(lat)

            bucket = cat_buckets.setdefault(
                q.category,
                {"ndcg": [], "mrr": [], "rec": [], "p3": [], "lat": []},
            )
            bucket["ndcg"].append(n10)
            bucket["mrr"].append(m10)
            bucket["rec"].append(r10)
            bucket["p3"].append(p3)
            bucket["lat"].append(lat)

            if q.query_id in ("Q01", "Q16", "Q31", "Q47"):
                query_examples.append(
                    {
                        "query_id": q.query_id,
                        "category": q.category,
                        "query": q.query,
                        "mode": mode,
                        "top3_skus": ranked_skus[:3],
                        "ndcg_at_10": round(n10, 4),
                        "latency_ms": round(lat, 2),
                    }
                )

        by_cat: dict[str, CategoryMetrics] = {}
        for cat, vals in sorted(cat_buckets.items()):
            by_cat[cat] = CategoryMetrics(
                query_count=len(vals["ndcg"]),
                ndcg_at_10=round(sum(vals["ndcg"]) / len(vals["ndcg"]), 4),
                mrr_at_10=round(sum(vals["mrr"]) / len(vals["mrr"]), 4),
                recall_at_10=round(sum(vals["rec"]) / len(vals["rec"]), 4),
                precision_at_3=round(sum(vals["p3"]) / len(vals["p3"]), 4),
                p50_latency_ms=round(percentile(vals["lat"], 50), 2),
                p95_latency_ms=round(percentile(vals["lat"], 95), 2),
            )

        per_mode_ndcg_series[mode] = ndcg_all
        per_mode_mrr_series[mode] = mrr_all
        per_mode_results[mode] = ModeBenchmarkResult(
            mode=mode,
            query_count=len(qrels),
            ndcg_at_10=round(sum(ndcg_all) / len(ndcg_all), 4),
            mrr_at_10=round(sum(mrr_all) / len(mrr_all), 4),
            recall_at_10=round(sum(rec_all) / len(rec_all), 4),
            precision_at_3=round(sum(p3_all) / len(p3_all), 4),
            p50_latency_ms=round(percentile(lat_all, 50), 2),
            p95_latency_ms=round(percentile(lat_all, 95), 2),
            mean_latency_ms=round(sum(lat_all) / len(lat_all), 2),
            by_category=by_cat,
        )

    significance = {
        "hybrid_vs_bm25_ndcg10": paired_ttest(
            per_mode_ndcg_series["bm25"], per_mode_ndcg_series["hybrid"]
        ),
        "hybrid_vs_vector_ndcg10": paired_ttest(
            per_mode_ndcg_series["vector"], per_mode_ndcg_series["hybrid"]
        ),
        "hybrid_rerank_vs_bm25_ndcg10": paired_ttest(
            per_mode_ndcg_series["bm25"], per_mode_ndcg_series["hybrid_rerank"]
        ),
        "hybrid_rerank_vs_vector_ndcg10": paired_ttest(
            per_mode_ndcg_series["vector"], per_mode_ndcg_series["hybrid_rerank"]
        ),
        "hybrid_rerank_vs_hybrid_ndcg10": paired_ttest(
            per_mode_ndcg_series["hybrid"], per_mode_ndcg_series["hybrid_rerank"]
        ),
        "hybrid_rerank_vs_bm25_mrr10": paired_ttest(
            per_mode_mrr_series["bm25"], per_mode_mrr_series["hybrid_rerank"]
        ),
        "hybrid_rerank_vs_vector_mrr10": paired_ttest(
            per_mode_mrr_series["vector"], per_mode_mrr_series["hybrid_rerank"]
        ),
    }

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "accelerator": "CPU (ONNX Runtime)",
        },
        "models": {
            "embedding_model": engine.embedding_model,
            "embedding_dim": engine.dense.embedding_dim if engine.dense else 0,
            "reranker_model": engine.reranker_model,
            "rrf_k": 60,
            "rerank_candidates": 25,
            "index_build_seconds": init_seconds,
        },
        "dataset": {
            "catalog_products": len(products),
            "qrel_queries": len(qrels),
            "categories": sorted({q.category for q in qrels}),
        },
        "modes": {m: res.model_dump() for m, res in per_mode_results.items()},
        "statistical_significance": significance,
        "sample_comparisons": query_examples,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (OUT_DIR / "RESULTS.md").write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def _render_markdown(payload: dict) -> str:
    modes = payload["modes"]
    sig = payload["statistical_significance"]
    ds = payload["dataset"]
    mdl = payload["models"]
    env = payload["environment"]

    lines = [
        "# Hybrid Search Real-Model Benchmark Results",
        "",
        f"- **Run timestamp (UTC):** `{payload['timestamp_utc']}`",
        f"- **Hardware / Runtime:** `{env['accelerator']}` on Python `{env['python']}`",
        f"- **Bi-Encoder:** `{mdl['embedding_model']}` (`{mdl['embedding_dim']}` dims, ONNX Runtime)",
        f"- **Cross-Encoder Reranker:** `{mdl['reranker_model']}` (top-`{mdl['rerank_candidates']}` RRF pool, `rrf_k={mdl['rrf_k']}`)",
        f"- **Dataset:** `{ds['catalog_products']}` industrial & hardware SKUs across 8 domains; `{ds['qrel_queries']}` graded relevance queries (`15` per category)",
        "",
        "## Overall Quality & Latency (60 Queries)",
        "",
        "| Retrieval Mode | NDCG@10 | MRR@10 | Recall@10 | P@3 | p50 Latency (ms) | p95 Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        r = modes[mode]
        lines.append(
            f"| `{mode}` | **{r['ndcg_at_10']:.4f}** | {r['mrr_at_10']:.4f} | "
            f"{r['recall_at_10']:.4f} | {r['precision_at_3']:.4f} | "
            f"{r['p50_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Query Category (NDCG@10)",
            "",
            "| Category (15 queries each) | BM25 | Vector (`bge-small`) | Hybrid (RRF) | Hybrid + Rerank |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for cat in ("exact_sku_code", "semantic_intent", "attribute_spec", "ambiguous_synonym"):
        lines.append(
            f"| `{cat}` | "
            f"{modes['bm25']['by_category'][cat]['ndcg_at_10']:.4f} | "
            f"{modes['vector']['by_category'][cat]['ndcg_at_10']:.4f} | "
            f"{modes['hybrid']['by_category'][cat]['ndcg_at_10']:.4f} | "
            f"**{modes['hybrid_rerank']['by_category'][cat]['ndcg_at_10']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "## Paired Two-Sided t-Tests (Per-Query Distribution, n=60)",
            "",
            "| Comparison | Metric | Mean Delta | t-statistic | p-value |",
            "|---|---|---:|---:|---:|",
        ]
    )
    pretty = [
        ("`hybrid` vs `bm25`", "NDCG@10", sig["hybrid_vs_bm25_ndcg10"]),
        ("`hybrid` vs `vector`", "NDCG@10", sig["hybrid_vs_vector_ndcg10"]),
        ("`hybrid_rerank` vs `bm25`", "NDCG@10", sig["hybrid_rerank_vs_bm25_ndcg10"]),
        ("`hybrid_rerank` vs `vector`", "NDCG@10", sig["hybrid_rerank_vs_vector_ndcg10"]),
        ("`hybrid_rerank` vs `hybrid`", "NDCG@10", sig["hybrid_rerank_vs_hybrid_ndcg10"]),
        ("`hybrid_rerank` vs `bm25`", "MRR@10", sig["hybrid_rerank_vs_bm25_mrr10"]),
        ("`hybrid_rerank` vs `vector`", "MRR@10", sig["hybrid_rerank_vs_vector_mrr10"]),
    ]
    for label, metric, s in pretty:
        lines.append(
            f"| {label} | {metric} | {s['mean_delta']:+.4f} | {s['t_statistic']:.4f} | `{s['p_value']:.6f}` |"
        )

    lines.extend(
        [
            "",
            "## Honest Scope & Latency Trade-Off Notes",
            "",
            "- All vectors and reranker scores are generated locally by real ONNX models (`fastembed`); zero synthetic or mocked scores are used.",
            "- Catalog size is 320 structured technical products with sibling hard negatives and 60 graded relevance queries (`qrels`). Absolute latency scales with candidate pool size (`rerank_candidates=25`), not total corpus size, when backed by PostgreSQL GIN FTS + `pgvector` HNSW (`sql/001_pgvector.sql`).",
            "- Cross-encoder reranking introduces measurable CPU latency overhead relative to BM25 and single-stage RRF; in latency-critical paths, `hybrid` (RRF without rerank) provides a fast low-latency fallback.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    result = run_evaluation()
    print(json.dumps(result["modes"], indent=2))
    print("\nSIGNIFICANCE:")
    print(json.dumps(result["statistical_significance"], indent=2))
