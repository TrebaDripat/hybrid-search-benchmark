from __future__ import annotations

import re
from rank_bm25 import BM25Okapi

from .models import Product

_SKU_OR_WORD_RE = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")


def tokenize_technical_text(text: str) -> list[str]:
    """SKU-aware tokenizer that preserves full part codes AND emits sub-tokens.

    For example, 'DRP-24V240W-S1' yields ['drp-24v240w-s1', 'drp', '24v240w', 's1']
    so exact SKU queries match strongly while partial attribute queries still recall.
    """
    lowered = text.lower()
    tokens: list[str] = []
    for raw in _SKU_OR_WORD_RE.findall(lowered):
        tokens.append(raw)
        if "-" in raw or "/" in raw or "." in raw:
            parts = [p for p in re.split(r"[-/.]", raw) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class BM25Retriever:
    """Lexical BM25Okapi retriever with SKU-preserving tokenization."""

    def __init__(self, products: list[Product]) -> None:
        self._products = products
        self._sku_index = {p.sku.lower(): idx for idx, p in enumerate(products)}
        tokenized = [tokenize_technical_text(p.to_lexical_text()) for p in products]
        self._bm25 = BM25Okapi(tokenized)

    def search(
        self,
        query: str,
        top_k: int = 50,
        allowed_indices: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        tokens = tokenize_technical_text(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        q_norm = query.strip().lower()

        ranked: list[tuple[int, float]] = []
        for idx, raw_score in enumerate(scores):
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            score = float(raw_score)
            # Exact full-SKU match boost ensures literal SKU lookup stays rank #1
            if q_norm == self._products[idx].sku.lower():
                score += 100.0
            if score > 0.0:
                ranked.append((idx, score))

        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]
