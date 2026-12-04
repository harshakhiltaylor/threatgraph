"""Token-budgeted answer context: graph facts, source excerpts and summaries.

Sections and what fills them:

- ``graph``: Text2Cypher ``rows`` (already keyed by the caller), then ``facts`` in the
  order given. The router orders facts deliberately (route-primary first, then local
  facts by score), so this module never re-sorts them.
- ``text``: chunk hits in the order given (reranked, best first).
- ``summary``: community ``reports``, then global-search ``points``.

Budget (tokens measured with ``corpus.chunk.approx_tokens`` on the item text):

1. Each section gets ``floor(budget * split[section])``. Sections are filled in the order
   graph, text, summary; what one leaves unused rolls over to the next.
2. Whatever is still unused after summary goes back to any section that still has items
   waiting, again in the order graph, text, summary.
3. Within a section items are taken in rank order. An item that does not fit what is left
   is skipped and smaller items after it may still go in. Items are never cut, except one
   larger than everything its section has been given so far: it is truncated to what is
   left, with ``TRUNC_MARKER``, provided at least ``MIN_TRUNC_TOKENS`` are left.

Keys are unique and stable for a given input (they do not depend on the budget): facts
``F<n>`` and points ``P<n>`` by position after dedupe, chunks ``C:<uid>``, reports
``R:<uid>``, rows keep their own key. Facts dedupe by text, chunks by uid, reports by uid,
points by text, rows by key; the first occurrence wins.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from src.corpus.chunk import approx_tokens

if TYPE_CHECKING:
    from src.retrieve.facts import Fact
    from src.retrieve.global_search import Point
    from src.retrieve.hybrid import Hit

Kind = Literal["fact", "chunk", "report", "point", "row"]

SECTIONS = ("graph", "text", "summary")
DEFAULT_SPLIT: Mapping[str, float] = {"graph": 0.4, "text": 0.35, "summary": 0.25}
TRUNC_MARKER = " …[truncated]"
MIN_TRUNC_TOKENS = 16
_SECTION_OF: dict[str, str] = {
    "row": "graph",
    "fact": "graph",
    "chunk": "text",
    "report": "summary",
    "point": "summary",
}
_HEADINGS = {
    "graph": "## Graph facts",
    "text": "## Source excerpts",
    "summary": "## Summaries",
}
# Delimiter tags used by the prompts (render's own plus the question delimiter). Any
# variant (case, spaces, attributes) inside item text is stripped, to a fixpoint.
_TAG_RE = re.compile(r"<\s*/?\s*(?:document|question|summaries)\b[^>]*>", re.IGNORECASE)


@dataclass
class ContextItem:
    key: str
    kind: Kind
    text: str
    ids: set[str] = field(default_factory=set)


@dataclass
class Context:
    items: list[ContextItem] = field(default_factory=list)
    empty: bool = True
    notes: list[str] = field(default_factory=list)


def _report_item(r: dict) -> ContextItem:
    uid = r["uid"]
    ids = {uid}
    try:
        findings = json.loads(r.get("findings_json") or "[]")
    except (TypeError, ValueError):
        findings = []
    parts = []
    for f in findings if isinstance(findings, list) else []:
        if isinstance(f, dict) and f.get("text"):
            parts.append(str(f["text"]))
            ids.update(str(x) for x in f.get("cited_ids") or [])
    text = f"{r.get('title') or uid}: {r.get('summary') or ''}".strip()
    if parts:
        text += " Findings: " + "; ".join(parts)
    return ContextItem(f"R:{uid}", "report", text, ids)


def _candidates(facts, chunks, reports, points, rows) -> list[ContextItem]:
    """All items, deduped and keyed, in section order and rank order within a section."""
    out: list[ContextItem] = []
    seen: set[str] = set()
    for r in rows:
        if r.key not in seen:
            seen.add(r.key)
            out.append(r)
    texts: set[str] = set()
    for f in facts:
        if f.text not in texts:
            texts.add(f.text)
            out.append(ContextItem(f"F{len(texts)}", "fact", f.text, set(f.uids)))
    for h in chunks:
        key = f"C:{h.uid}"
        if key not in seen:
            seen.add(key)
            out.append(ContextItem(key, "chunk", h.text, {h.uid}))
    for rep in reports:
        item = _report_item(rep)
        if item.key not in seen:
            seen.add(item.key)
            out.append(item)
    ptexts: set[str] = set()
    for p in points:
        if p.text not in ptexts:
            ptexts.add(p.text)
            ids = set(p.community_uids) | set(p.cited_ids)
            out.append(ContextItem(f"P{len(ptexts)}", "point", p.text, ids))
    return out


def _truncate(text: str, tokens: int) -> str:
    keep = max(tokens * 4 - len(TRUNC_MARKER), 0)
    return text[:keep].rstrip() + TRUNC_MARKER


def build_context(
    *,
    facts: list[Fact],
    chunks: list[Hit],
    reports: list[dict],
    points: list[Point],
    rows: list[ContextItem],
    budget_tokens: int,
    split: Mapping[str, float] | None = None,
    notes: list[str] | None = None,
) -> Context:
    """Fill the graph, text and summary sections within ``budget_tokens`` (see the module
    docstring for the rules). ``empty`` is ``not items``; ``notes`` pass through."""
    split = dict(DEFAULT_SPLIT if split is None else split)
    if set(split) != set(SECTIONS) or any(v < 0 for v in split.values()):
        raise ValueError(f"split needs non-negative {SECTIONS}, got {split!r}")
    if sum(split.values()) > 1.0 + 1e-9:
        raise ValueError(f"split must sum to at most 1, got {split!r}")
    budget = max(int(budget_tokens), 0)

    cands = _candidates(facts, chunks, reports, points, rows)
    cost = [approx_tokens(c.text) for c in cands]
    taken: dict[int, ContextItem] = {}
    pending = {
        s: [i for i, c in enumerate(cands) if _SECTION_OF[c.kind] == s]
        for s in SECTIONS
    }
    given = dict.fromkeys(SECTIONS, 0)  # all budget a section has been allotted so far

    def fill(section: str, room: int) -> int:
        given[section] += room
        used = 0
        for i in pending[section]:
            if i in taken:
                continue
            left = room - used
            if cost[i] <= left:
                taken[i] = cands[i]
                used += cost[i]
            elif cost[i] > given[section] and left >= MIN_TRUNC_TOKENS:
                taken[i] = replace(cands[i], text=_truncate(cands[i].text, left))
                used += approx_tokens(taken[i].text)
        return used

    carry = 0
    for s in SECTIONS:
        room = math.floor(budget * split[s]) + carry
        carry = room - fill(s, room)
    left = budget - sum(approx_tokens(c.text) for c in taken.values())
    for s in SECTIONS:
        if left > 0 and any(i not in taken for i in pending[s]):
            left -= fill(s, left)

    items = [taken[i] for i in sorted(taken)]
    return Context(items=items, empty=not items, notes=list(notes or []))


def neutralise(text: str) -> str:
    """Strip delimiter tags (``<document>``, ``<question>``, ``<summaries>``, any case,
    spacing or attributes) until none is left, so item text cannot close or open one."""
    while True:
        new = _TAG_RE.sub("", text)
        if new == text:
            return text
        text = new


def render(ctx: Context) -> str:
    """The context as prompt text: ``## Notes`` (if any), then ``## Graph facts``,
    ``## Source excerpts`` (each excerpt in ``<document>`` tags) and ``## Summaries``
    (inside ``<summaries>`` tags); empty sections are omitted. Items read ``[key] text``."""
    by_section: dict[str, list[str]] = {s: [] for s in SECTIONS}
    for it in ctx.items:
        line = f"[{it.key}] {neutralise(it.text)}"
        if it.kind == "chunk":
            line = f"<document>\n{line}\n</document>"
        by_section[_SECTION_OF[it.kind]].append(line)
    blocks: list[str] = []
    if ctx.notes:
        blocks.append("## Notes\n" + "\n".join(f"- {neutralise(n)}" for n in ctx.notes))
    for s in SECTIONS:
        lines = by_section[s]
        if not lines:
            continue
        if s == "summary":
            lines = ["<summaries>", *lines, "</summaries>"]
        blocks.append(_HEADINGS[s] + "\n" + "\n".join(lines))
    return "\n\n".join(blocks)
