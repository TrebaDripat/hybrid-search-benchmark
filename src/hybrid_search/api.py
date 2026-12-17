from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .dataset import load_or_generate_dataset
from .engine import HybridSearchEngine
from .models import CatalogStats, SearchRequest, SearchResponse


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    if "*" in origins:
        raise ValueError("Wildcard CORS '*' is prohibited; specify explicit origins.")
    return origins


def create_app(engine: HybridSearchEngine | None = None) -> FastAPI:
    app = FastAPI(
        title="Hybrid E-Commerce Retrieval API",
        version="1.0.0",
        description="BM25 + ONNX dense embeddings + Reciprocal Rank Fusion + Cross-Encoder reranking.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    state_engine: dict[str, HybridSearchEngine | None] = {"instance": engine}

    def get_engine() -> HybridSearchEngine:
        if state_engine["instance"] is None:
            products, _ = load_or_generate_dataset()
            state_engine["instance"] = HybridSearchEngine(products=products)
        return state_engine["instance"]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/stats", response_model=CatalogStats)
    def stats() -> CatalogStats:
        return get_engine().stats()

    @app.post("/v1/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        eng = get_engine()
        try:
            return eng.search(
                query=req.query,
                mode=req.mode,
                top_k=req.top_k,
                category=req.category,
                rerank_candidates=req.rerank_candidates,
                rrf_k=req.rrf_k,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


@lru_cache(maxsize=1)
def get_default_app() -> FastAPI:
    return create_app()


app = get_default_app()
