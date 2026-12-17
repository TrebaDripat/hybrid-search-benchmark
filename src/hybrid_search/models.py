from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SearchMode = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]
QueryCategory = Literal[
    "exact_sku_code",
    "semantic_intent",
    "attribute_spec",
    "ambiguous_synonym",
]


class Product(BaseModel):
    product_id: str
    sku: str
    title: str
    brand: str
    category: str
    description: str
    specs: dict[str, str] = Field(default_factory=dict)
    price_usd: float = Field(ge=0)

    def to_lexical_text(self) -> str:
        spec_text = " ".join(f"{k} {v}" for k, v in self.specs.items())
        return f"{self.sku} {self.sku} {self.title} {self.brand} {self.category} {self.description} {spec_text}"

    def to_neural_text(self) -> str:
        spec_text = ", ".join(f"{k}: {v}" for k, v in self.specs.items())
        return (
            f"SKU: {self.sku}. {self.title} by {self.brand} ({self.category}). "
            f"{self.description} Specifications: {spec_text}."
        )


class QrelQuery(BaseModel):
    query_id: str
    query: str
    category: QueryCategory
    relevance: dict[str, int]  # sku -> graded relevance (2 = exact/primary, 1 = partial/alternative)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    mode: SearchMode = "hybrid_rerank"
    top_k: int = Field(default=10, ge=1, le=50)
    category: str | None = Field(default=None, max_length=100)
    rerank_candidates: int = Field(default=25, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)


class SearchHit(BaseModel):
    rank: int
    product_id: str
    sku: str
    title: str
    brand: str
    category: str
    price_usd: float
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    latency_ms: float
    total_catalog_size: int
    hits: list[SearchHit]


class CatalogStats(BaseModel):
    total_products: int
    categories: dict[str, int]
    embedding_model: str
    reranker_model: str
    embedding_dim: int


class CategoryMetrics(BaseModel):
    query_count: int
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_10: float
    precision_at_3: float
    p50_latency_ms: float
    p95_latency_ms: float


class ModeBenchmarkResult(BaseModel):
    mode: SearchMode
    query_count: int
    ndcg_at_10: float
    mrr_at_10: float
    recall_at_10: float
    precision_at_3: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float
    by_category: dict[str, CategoryMetrics]
