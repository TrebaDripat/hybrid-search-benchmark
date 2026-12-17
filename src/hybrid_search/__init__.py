"""Hybrid e-commerce retrieval engine with real ONNX neural models and IR evaluation."""

from .engine import HybridSearchEngine, SearchMode
from .models import (
    CatalogStats,
    ModeBenchmarkResult,
    Product,
    QrelQuery,
    SearchHit,
    SearchRequest,
    SearchResponse,
)

__all__ = [
    "CatalogStats",
    "HybridSearchEngine",
    "ModeBenchmarkResult",
    "Product",
    "QrelQuery",
    "SearchHit",
    "SearchMode",
    "SearchRequest",
    "SearchResponse",
]
