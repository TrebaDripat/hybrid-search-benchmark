from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hybrid_search.api import create_app
from hybrid_search.bm25 import tokenize_technical_text
from hybrid_search.dataset import load_or_generate_dataset, validate_dataset
from hybrid_search.engine import HybridSearchEngine, reciprocal_rank_fusion
from hybrid_search.metrics import mrr_at_k, ndcg_at_k, paired_ttest, precision_at_k, recall_at_k


@pytest.fixture(scope="module")
def dataset():
    return load_or_generate_dataset()


@pytest.fixture(scope="module")
def engine(dataset):
    products, _ = dataset
    return HybridSearchEngine(products=products, load_neural=True)


@pytest.fixture(scope="module")
def client(engine):
    return TestClient(create_app(engine=engine))


def test_dataset_integrity(dataset):
    products, qrels = dataset
    validate_dataset(products, qrels)
    assert len(products) == 320
    assert len(qrels) == 60
    assert len({p.category for p in products}) == 8


def test_sku_aware_tokenizer():
    tokens = tokenize_technical_text("DRP-24V240W-S1 replacement")
    assert "drp-24v240w-s1" in tokens
    assert "drp" in tokens
    assert "24v240w" in tokens
    assert "s1" in tokens
    assert "replacement" in tokens


def test_rrf_rank_only_scale_invariance():
    list_a = [(10, 9999.0), (20, 1.0)]
    list_b = [(20, 0.99), (10, 0.10), (30, 0.05)]
    fused = reciprocal_rank_fusion([list_a, list_b], rrf_k=60)
    scores = dict(fused)
    assert pytest.approx(scores[10], rel=1e-9) == (1 / 61 + 1 / 62)
    assert pytest.approx(scores[20], rel=1e-9) == (1 / 62 + 1 / 61)
    assert scores[10] == pytest.approx(scores[20], rel=1e-9)
    assert scores[30] < scores[10]


def test_ir_metrics_exact_math():
    qrel = {"A": 2, "B": 1}
    assert ndcg_at_k(["A", "B", "C"], qrel, k=10) == pytest.approx(1.0)
    assert ndcg_at_k(["C", "A", "B"], qrel, k=10) < 1.0
    assert mrr_at_k(["C", "A", "B"], qrel, k=10) == pytest.approx(0.5)
    assert recall_at_k(["C", "A", "D"], qrel, k=3) == pytest.approx(0.5)
    assert precision_at_k(["C", "A", "B"], qrel, k=3) == pytest.approx(2 / 3)

    tt = paired_ttest([0.5, 0.5, 0.5, 0.5], [0.8, 0.85, 0.9, 0.82])
    assert tt["mean_delta"] > 0.3
    assert tt["p_value"] < 0.01


def test_api_health_stats_and_validation(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    stats = client.get("/v1/stats")
    assert stats.status_code == 200
    body = stats.json()
    assert body["total_products"] == 320
    assert body["embedding_dim"] == 384

    bad = client.post("/v1/search", json={"query": "", "mode": "hybrid_rerank"})
    assert bad.status_code == 422


def test_api_search_modes_and_category_filter(client):
    for mode in ("bm25", "vector", "hybrid", "hybrid_rerank"):
        res = client.post(
            "/v1/search",
            json={"query": "DRP-24V240W-S1", "mode": mode, "top_k": 5},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["mode"] == mode
        assert len(data["hits"]) > 0

    # Exact SKU lookup must place exact SKU #1 in hybrid_rerank
    sku_res = client.post(
        "/v1/search",
        json={"query": "DRP-24V240W-S1", "mode": "hybrid_rerank", "top_k": 5},
    ).json()
    assert sku_res["hits"][0]["sku"] == "DRP-24V240W-S1"

    # Category filter must return only matching category products
    cat_res = client.post(
        "/v1/search",
        json={
            "query": "power supply",
            "mode": "hybrid",
            "top_k": 5,
            "category": "Industrial Power Supplies",
        },
    ).json()
    assert len(cat_res["hits"]) == 5
    assert all(h["category"] == "Industrial Power Supplies" for h in cat_res["hits"])


def test_eval_regression_gate_hybrid_rerank_beats_single_modes(engine, dataset):
    """CI eval gate: Hybrid + Cross-Encoder Rerank must outperform BM25 and Vector baselines."""
    _, qrels = dataset
    scores: dict[str, list[float]] = {"bm25": [], "vector": [], "hybrid": [], "hybrid_rerank": []}

    for mode in scores:
        for q in qrels:
            resp = engine.search(q.query, mode=mode, top_k=10, rerank_candidates=25, rrf_k=60)  # type: ignore[arg-type]
            ranked_skus = [h.sku for h in resp.hits]
            scores[mode].append(ndcg_at_k(ranked_skus, q.relevance, k=10))

    mean_bm25 = sum(scores["bm25"]) / len(qrels)
    mean_vec = sum(scores["vector"]) / len(qrels)
    mean_hyb = sum(scores["hybrid"]) / len(qrels)
    mean_rerank = sum(scores["hybrid_rerank"]) / len(qrels)

    assert mean_hyb > mean_bm25
    assert mean_hyb > mean_vec
    assert mean_rerank > mean_bm25
    assert mean_rerank > mean_vec
    assert mean_rerank >= 0.85
