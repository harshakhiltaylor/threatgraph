"""Embedders and rerankers: real BGE models (local) and deterministic test fakes."""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from src.config import Settings

_TOKEN = re.compile(r"\w+")
_FAKE_DIM = 32


def _words(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _resolve_device(device: str) -> str:
    if device == "mps":
        import torch

        if not torch.backends.mps.is_available():
            return "cpu"
    return device


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class BgeEmbedder:
    """bge-m3 via sentence-transformers; model loads on first embed()."""

    def __init__(
        self,
        model_name: str,
        batch_size: int = 32,
        device: str = "mps",
        dim: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.dim = dim
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name, device=_resolve_device(self.device)
            )
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = self._load().encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder for tests.

    Tokens are lowercase \\w+ words, bucketed with blake2b (stable across
    processes, unlike built-in hash()). Rows are L2-normalised; a text with
    no tokens maps to the all-zero vector (never NaN).
    """

    def __init__(self, dim: int = _FAKE_DIM) -> None:
        self.dim = dim

    def _bucket(self, word: str) -> int:
        digest = hashlib.blake2b(word.encode("utf-8"), digest_size=4).digest()
        return int.from_bytes(digest, "big") % self.dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for w in _words(text):
                out[i, self._bucket(w)] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out


class BgeReranker:
    """bge-reranker-v2-m3 CrossEncoder; loads on first score()."""

    def __init__(self, model_name: str, device: str = "mps") -> None:
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name, device=_resolve_device(self.device)
            )
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self._load().predict(
            [(query, p) for p in passages], show_progress_bar=False
        )
        return [float(s) for s in scores]


class OverlapReranker:
    """Jaccard similarity of lowercase word sets (test fake)."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(_words(query))
        out = []
        for p in passages:
            ps = set(_words(p))
            union = q | ps
            out.append(len(q & ps) / len(union) if union else 0.0)
        return out


def get_embedder(settings: Settings, fake: bool = False) -> Embedder:
    if fake:
        return HashEmbedder(_FAKE_DIM)
    return BgeEmbedder(
        settings.embed_model, device=settings.torch_device, dim=settings.embed_dim
    )


def get_reranker(settings: Settings, fake: bool = False) -> Reranker:
    if fake:
        return OverlapReranker()
    return BgeReranker(settings.rerank_model, device=settings.torch_device)
