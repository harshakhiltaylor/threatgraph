"""Evaluated systems: closed-book LLM, chunk-vector RAG, Text2Cypher-only and the full system.

``VectorRAG`` and ``GraphOnlyT2C`` build a ``Context`` and call ``answer()``, so they share
``ANSWER_SYSTEM`` and its empty-context abstention with the full system. ``ClosedBook`` is the
memorisation control: it calls the LLM directly with ``CLOSED_BOOK_SYSTEM`` and no context.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from src.answer.generate import ABSTAIN_TEXT, CLOSED_BOOK_SYSTEM, answer
from src.config import Settings
from src.llm import LLM, LLMFailure
from src.retrieve.context import Context, ContextItem, build_context, render
from src.retrieve.hybrid import vector_search
from src.retrieve.query_analysis import QType
from src.retrieve.router import row_item
from src.retrieve.text2cypher import Text2Cypher

# The baselines get no question-type hint (the QType hint line says "answer directly").
_QTYPE = QType.ID_LOOKUP

# ClosedBook abstention heuristic: the fixed abstention text, an empty reply, or a refusal /
# no-knowledge phrase. Deliberately narrow: hedged answers ("I am unsure of X, but ...") are
# attempts, not abstentions.
_REFUSAL_RE = re.compile(
    r"(i\s+(?:do\s*not|don't|dont)\s+(?:know|have)\b"
    r"|i\s+(?:cannot|can't|can not|am unable to|am not able to)\b"
    r"|i'?m\s+(?:sorry|unable|not able)\b"
    r"|i\s+am\s+(?:sorry|not\s+aware)\b"
    r"|\bno\s+(?:information|data|knowledge)\s+(?:is\s+)?(?:available|about|on)\b"
    r"|\b(?:not|insufficient)\s+(?:enough|sufficient)\s+information\b"
    r"|\bunable\s+to\s+(?:answer|provide|find|determine)\b)",
    re.IGNORECASE,
)


def detect_abstention(text: str) -> bool:
    t = (text or "").strip()
    return not t or ABSTAIN_TEXT in t or bool(_REFUSAL_RE.search(t))


@dataclass
class SystemOutput:
    answer: str
    abstained: bool
    retrieved_ids: list[str] = field(default_factory=list)
    context_text: str = ""
    llm_seconds: float = 0.0
    elapsed_ms: int = 0


class System(Protocol):
    name: str

    def run(self, question: str) -> SystemOutput: ...


def ranked_ids(items: list[ContextItem]) -> list[str]:
    """Context item IDs in rank order (within an item, sorted), deduplicated."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        for uid in sorted(item.ids):
            if uid not in seen:
                seen.add(uid)
                out.append(uid)
    return out


def _from_context(question, llm, settings, ctx: Context, t0: float, pre_llm: float = 0.0):
    t1 = time.perf_counter()
    ans = answer(llm, settings, question, ctx, _QTYPE)
    return SystemOutput(
        answer=ans.text,
        abstained=ans.abstained,
        retrieved_ids=ranked_ids(ctx.items),
        context_text=render(ctx) if not ctx.empty else "",
        llm_seconds=pre_llm + time.perf_counter() - t1,
        elapsed_ms=int((time.perf_counter() - t0) * 1000),
    )


class ClosedBook:
    name = "closed_book"

    def __init__(self, llm: LLM, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings

    def run(self, question: str) -> SystemOutput:
        t0 = time.perf_counter()
        try:
            raw = self.llm.text(system=CLOSED_BOOK_SYSTEM, user=question, role="answer")
            text = (raw or "").strip()
            abstained = detect_abstention(text)
            if not text:
                text = ABSTAIN_TEXT
        except LLMFailure as e:
            text, abstained = f"{ABSTAIN_TEXT} (model unavailable: {e.reason})", True
        dt = time.perf_counter() - t0
        return SystemOutput(text, abstained, [], "", dt, int(dt * 1000))


class VectorRAG:
    name = "vector_rag"

    def __init__(self, db, embedder, llm: LLM, settings: Settings, k: int = 8) -> None:
        self.db, self.embedder, self.llm, self.settings, self.k = db, embedder, llm, settings, k

    def run(self, question: str) -> SystemOutput:
        t0 = time.perf_counter()
        hits = vector_search(self.db, self.embedder, question, "chunk_emb", self.k)
        ctx = build_context(
            facts=[], chunks=hits, reports=[], points=[], rows=[],
            budget_tokens=self.settings.context_budget_tokens,
        )  # fmt: skip
        return _from_context(question, self.llm, self.settings, ctx, t0)


class GraphOnlyT2C:
    name = "t2c_only"

    def __init__(self, db, llm: LLM, settings: Settings) -> None:
        self.llm, self.settings = llm, settings
        self.t2c = Text2Cypher(db, llm, settings)

    def run(self, question: str) -> SystemOutput:
        t0 = time.perf_counter()
        res = self.t2c.run(question)
        pre = time.perf_counter() - t0  # Text2Cypher drafts with the LLM
        rows = (
            [row_item(i, r) for i, r in enumerate(res.rows, start=1)]
            if res.status == "ok"
            else []
        )  # not ok: empty context, so answer() abstains without a call
        ctx = build_context(
            facts=[], chunks=[], reports=[], points=[], rows=rows,
            budget_tokens=self.settings.context_budget_tokens,
        )  # fmt: skip
        return _from_context(question, self.llm, self.settings, ctx, t0, pre)


class FullSystem:
    name = "full"

    def __init__(self, service) -> None:
        self.service = service

    def run(self, question: str) -> SystemOutput:
        res = self.service.ask(question)
        ctx = res.retrieval.context
        return SystemOutput(
            answer=res.answer.text,
            abstained=res.answer.abstained,
            retrieved_ids=ranked_ids(ctx.items),
            context_text=render(ctx) if not ctx.empty else "",
            llm_seconds=res.llm_seconds,
            elapsed_ms=res.elapsed_ms,
        )
