from __future__ import annotations

import time
from collections import Counter

from .bm25 import BM25Retriever
from .models import CatalogStats, Product, SearchHit, SearchMode, SearchResponse
from .neural import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    DenseVectorRetriever,
)


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    rrf_k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Rank-only Reciprocal Rank Fusion (Cormack et al., 2009).

    Combines heterogeneous scoring scales (BM25 unbounded logits vs cosine [-1, 1])
    using 1-based rank positions: sum_i weight_i / (rrf_k + rank_i).
    """
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    fused: dict[int, float] = {}
    for ranked, weight in zip(ranked_lists, weights):
        for rank_1based, (doc_idx, _score) in enumerate(ranked, start=1):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + (weight / (rrf_k + rank_1based))

    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


class HybridSearchEngine:
    """Four-mode retrieval engine: bm25, vector, hybrid (RRF), and hybrid_rerank."""

    def __init__(
        self,
        products: list[Product],
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model: str = DEFAULT_RERANKER_MODEL,
        cache_dir: str | None = None,
        load_neural: bool = True,
    ) -> None:
        if not products:
            raise ValueError("products catalog must not be empty")

        self.products = products
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self._category_to_indices: dict[str, set[int]] = {}
        for idx, p in enumerate(products):
            self._category_to_indices.setdefault(p.category.lower(), set()).add(idx)

        self.bm25 = BM25Retriever(products)
        self.dense: DenseVectorRetriever | None = None
        self.reranker: CrossEncoderReranker | None = None

        if load_neural:
            self.dense = DenseVectorRetriever(
                products,
                model_name=embedding_model,
                cache_dir=cache_dir,
            )
            self.reranker = CrossEncoderReranker(
                model_name=reranker_model,
                cache_dir=cache_dir,
            )

    def stats(self) -> CatalogStats:
        counts = Counter(p.category for p in self.products)
        return CatalogStats(
            total_products=len(self.products),
            categories=dict(sorted(counts.items())),
            embedding_model=self.embedding_model,
            reranker_model=self.reranker_model,
            embedding_dim=self.dense.embedding_dim if self.dense is not None else 0,
        )

    def _allowed_indices(self, category: str | None) -> set[int] | None:
        if not category:
            return None
        return self._category_to_indices.get(category.strip().lower(), set())

    def search(
        self,
        query: str,
        mode: SearchMode = "hybrid_rerank",
        top_k: int = 10,
        category: str | None = None,
        rerank_candidates: int = 25,
        rrf_k: int = 60,
    ) -> SearchResponse:
        t0 = time.perf_counter()
        allowed = self._allowed_indices(category)
        if allowed is not None and len(allowed) == 0:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SearchResponse(
                query=query,
                mode=mode,
                latency_ms=round(elapsed, 3),
                total_catalog_size=len(self.products),
                hits=[],
            )

        candidate_depth = max(top_k * 3, rerank_candidates, 50)
        bm25_ranks: dict[int, int] = {}
        vector_ranks: dict[int, int] = {}
        rerank_scores: dict[int, float] = {}

        if mode == "bm25":
            ranked = self.bm25.search(query, top_k=top_k, allowed_indices=allowed)
            bm25_ranks = {idx: r for r, (idx, _) in enumerate(ranked, start=1)}
            final_pairs = ranked[:top_k]

        elif mode == "vector":
            if self.dense is None:
                raise RuntimeError("DenseVectorRetriever is not loaded")
            ranked = self.dense.search(query, top_k=top_k, allowed_indices=allowed)
            vector_ranks = {idx: r for r, (idx, _) in enumerate(ranked, start=1)}
            final_pairs = ranked[:top_k]

        elif mode in ("hybrid", "hybrid_rerank"):
            if self.dense is None:
                raise RuntimeError("DenseVectorRetriever is not loaded")
            bm25_hits = self.bm25.search(query, top_k=candidate_depth, allowed_indices=allowed)
            vec_hits = self.dense.search(query, top_k=candidate_depth, allowed_indices=allowed)
            bm25_ranks = {idx: r for r, (idx, _) in enumerate(bm25_hits, start=1)}
            vector_ranks = {idx: r for r, (idx, _) in enumerate(vec_hits, start=1)}

            fused = reciprocal_rank_fusion([bm25_hits, vec_hits], rrf_k=rrf_k)

            if mode == "hybrid":
                final_pairs = fused[:top_k]
            else:
                if self.reranker is None:
                    raise RuntimeError("CrossEncoderReranker is not loaded")
                pool_size = max(top_k, rerank_candidates)
                candidate_indices = [idx for idx, _ in fused[:pool_size]]
                candidate_products = [self.products[idx] for idx in candidate_indices]
                ce_scores = self.reranker.score_candidates(query, candidate_products)
                rerank_scores = {
                    idx: sc for idx, sc in zip(candidate_indices, ce_scores)
                }
                q_norm = query.strip().lower()
                # Preserve exact literal SKU matches while ranking all candidates via cross-encoder
                scored = []
                for idx, ce_score in zip(candidate_indices, ce_scores):
                    exact_sku = 1 if self.products[idx].sku.lower() == q_norm else 0
                    scored.append((idx, exact_sku, ce_score))
                scored.sort(key=lambda item: (-item[1], -item[2], item[0]))
                final_pairs = [(idx, ce_score) for idx, _, ce_score in scored[:top_k]]
        else:
            raise ValueError(f"Unsupported search mode: {mode}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        hits = [
            SearchHit(
                rank=rank,
                product_id=self.products[idx].product_id,
                sku=self.products[idx].sku,
                title=self.products[idx].title,
                brand=self.products[idx].brand,
                category=self.products[idx].category,
                price_usd=self.products[idx].price_usd,
                score=round(float(score), 6),
                bm25_rank=bm25_ranks.get(idx),
                vector_rank=vector_ranks.get(idx),
                rerank_score=(
                    round(float(rerank_scores[idx]), 6) if idx in rerank_scores else None
                ),
            )
            for rank, (idx, score) in enumerate(final_pairs, start=1)
        ]

        return SearchResponse(
            query=query,
            mode=mode,
            latency_ms=round(elapsed_ms, 3),
            total_catalog_size=len(self.products),
            hits=hits,
        )
