"""ThreatGraphService: retrieval plus answer generation behind one ``ask``."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from src.answer.citations import MARKER_RE
from src.answer.generate import ABSTAIN_TEXT, Answer, answer
from src.answer.names import candidate_names, fetch_by_names
from src.answer.navigator import navigator_layer
from src.config import MODEL_FIELDS, Settings, is_cloud_model
from src.db import GraphDB
from src.embed import Embedder, HashEmbedder, Reranker, get_embedder, get_reranker
from src.extract.resolver import AliasIndex, EntityResolver
from src.llm import LLM, FakeLLM, LLMFailure, OllamaLLM, ensure_model
from src.retrieve.router import RetrievalResult, Retriever

log = logging.getLogger(__name__)


@dataclass
class AskResult:
    question: str
    answer: Answer
    retrieval: RetrievalResult
    navigator: dict | None
    llm_seconds: float
    elapsed_ms: int


def load_revoked(settings: Settings) -> dict[str, str]:
    """Revoked-technique map (old -> current) from ``attack_revoked.json``; empty if absent."""
    path = settings.data_dir / "processed" / "attack_revoked.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _refuse_cloud(settings: Settings) -> None:
    for f in MODEL_FIELDS:
        m = getattr(settings, f)
        if is_cloud_model(m):
            raise RuntimeError(
                f"{f}={m!r} is a cloud model; cloud models are not allowed (zero-cost rule)"
            )


def _vector_dim(db: GraphDB) -> int | None:
    rows = db.run(
        "SHOW INDEXES YIELD name, options WHERE name = 'chunk_emb' RETURN options"
    )
    if not rows:
        return None
    return int(rows[0]["options"]["indexConfig"]["vector.dimensions"])


def fake_service_llm() -> FakeLLM:
    """Deterministic offline LLM: structured calls fail (callers fall back to rules or
    zero points); the answer cites the first context key."""

    def respond(system: str, user: str, schema: type | None) -> Any:
        if schema is not None:
            return LLMFailure("invalid_json", "fake llm has no structured output")
        context = user.split("</question>", 1)[-1]
        m = MARKER_RE.search(context)
        cite = f" [{m.group(1)}]" if m else ""
        return f"Based on the retrieved context{cite}."

    return FakeLLM(respond)


class ThreatGraphService:
    def __init__(
        self,
        settings: Settings,
        *,
        fake: bool = False,
        db: GraphDB | None = None,
        llm: LLM | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        _refuse_cloud(settings)
        self.settings = settings
        self.fake = fake
        self._owns_db = db is None
        self._owns_llm = llm is None
        self.db = db or GraphDB.from_settings(settings)
        try:
            if llm is None:
                if fake:
                    llm = fake_service_llm()
                else:
                    ensure_model(settings)
                    llm = OllamaLLM(
                        settings, settings.data_dir / "cache" / "llm.sqlite"
                    )
            self.llm = llm
            if embedder is None:
                if fake:
                    embedder = HashEmbedder(_vector_dim(self.db) or settings.embed_dim)
                else:
                    embedder = get_embedder(settings)
            self.embedder = embedder
            self.reranker = reranker or get_reranker(settings, fake=fake)
            self.resolver = EntityResolver(
                self.db, self.embedder, self.llm, settings, AliasIndex.from_db(self.db)
            )
            self.revoked = load_revoked(settings)
            self.retriever = Retriever(
                self.db,
                self.llm,
                self.embedder,
                self.reranker,
                self.resolver,
                settings,
                self.revoked,
            )
        except BaseException:
            self.close()
            raise

    def ask(self, question: str) -> AskResult:
        t0 = time.perf_counter()
        r = self.retriever.retrieve(question)
        llm_seconds = 0.0
        if r.route == "ERROR":
            ans = Answer(
                text=f"{ABSTAIN_TEXT} (query analysis failed)",
                abstained=True,
                model=self.settings.model_for("answer"),
            )
        else:
            t1 = time.perf_counter()
            ans = answer(
                self.llm,
                self.settings,
                question,
                r.context,
                r.analysis.qtype,
                resolve_names=lambda t: fetch_by_names(self.db, candidate_names(t)),
            )
            llm_seconds = time.perf_counter() - t1
        nav = (
            navigator_layer(
                r.technique_uids,
                name=f"ThreatGraph: {question[:60]}",
                attack_version=self.settings.attack_version,
            )
            if r.technique_uids
            else None
        )
        return AskResult(
            question=question,
            answer=ans,
            retrieval=r,
            navigator=nav,
            llm_seconds=llm_seconds,
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    def close(self) -> None:
        if self._owns_llm and hasattr(getattr(self, "llm", None), "close"):
            self.llm.close()
        if self._owns_db and getattr(self, "db", None) is not None:
            self.db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_navigator(layer: dict, settings: Settings, *, fake: bool = False) -> Path:
    name = "navigator_fake.json" if fake else "navigator_last.json"
    path = settings.data_dir / "processed" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layer, indent=2), encoding="utf-8")
    return path
