"""Cross-encoder reranking of fused hits."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.embed import Reranker
    from src.retrieve.hybrid import Hit


def rerank(
    reranker: Reranker, query: str, hits: list[Hit], top_n: int = 10
) -> list[Hit]:
    """Score all hits in one reranker call, replace ``score``, return top ``top_n`` best first."""
    if not hits:
        return []
    scores = reranker.score(query, [h.text for h in hits])
    ranked = sorted(zip(hits, scores), key=lambda p: -p[1])  # stable on ties
    return [replace(h, score=float(s)) for h, s in ranked[:top_n]]
