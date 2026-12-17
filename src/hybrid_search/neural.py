from __future__ import annotations

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .models import Product

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class DenseVectorRetriever:
    """Real ONNX neural bi-encoder retriever via fastembed (zero mocks)."""

    def __init__(
        self,
        products: list[Product],
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._products = products
        self._embedder = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        corpus = [p.to_neural_text() for p in products]
        raw_vectors = np.vstack(list(self._embedder.embed(corpus))).astype(np.float32)
        norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._doc_matrix = raw_vectors / norms
        self.embedding_dim = int(self._doc_matrix.shape[1])

    def search(
        self,
        query: str,
        top_k: int = 50,
        allowed_indices: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        q_vec = next(iter(self._embedder.query_embed(query))).astype(np.float32)
        norm = float(np.linalg.norm(q_vec))
        if norm > 0.0:
            q_vec = q_vec / norm

        similarities = self._doc_matrix @ q_vec
        if allowed_indices is not None:
            mask = np.full(len(self._products), -np.inf, dtype=np.float32)
            for idx in allowed_indices:
                mask[idx] = similarities[idx]
            similarities = mask

        k = min(top_k, len(self._products))
        if k <= 0:
            return []

        top_indices = np.argpartition(-similarities, kth=k - 1)[:k]
        sorted_indices = sorted(
            (int(i) for i in top_indices if np.isfinite(similarities[i])),
            key=lambda i: (-float(similarities[i]), i),
        )
        return [(idx, float(similarities[idx])) for idx in sorted_indices]


class CrossEncoderReranker:
    """Real ONNX cross-encoder reranker via fastembed (zero mocks)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._reranker = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

    def score_candidates(self, query: str, products: list[Product]) -> list[float]:
        if not products:
            return []
        docs = [p.to_neural_text() for p in products]
        return [float(s) for s in self._reranker.rerank(query=query, documents=docs)]
