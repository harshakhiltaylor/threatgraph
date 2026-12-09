"""Advisory chunking, the lexical graph (Document/Chunk/MENTIONS) and the corpus run."""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.corpus import cisa
from src.graph.embeddings import embed_nodes
from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ids import extract_ids
from src.ingest.loader import load_batch

if TYPE_CHECKING:
    from src.config import Settings
    from src.corpus.cisa import Advisory
    from src.db import GraphDB
    from src.embed import Embedder

log = logging.getLogger(__name__)

_PARA = re.compile(r"\n\s*\n")
_SENT = re.compile(r"(?<=[.!?])\s+")
# extract_ids kind -> graph label
_MENTION_LABELS = {
    "cve": "Vulnerability",
    "technique": "Technique",
    "group": "ThreatActor",
    "software": "Software",
    "mitigation": "Mitigation",
    "campaign": "Campaign",
    "cwe": "Weakness",
    "capec": "AttackPattern",
}
EMBED_LABELS = ["Chunk", "Technique", "ThreatActor", "Software", "Vulnerability"]


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


@dataclass
class Chunk:
    uid: str
    doc_uid: str
    position: int
    heading: str
    text: str
    token_count: int


def _hard_split(s: str, max_chars: int) -> list[str]:
    return [s[i : i + max_chars] for i in range(0, len(s), max_chars)]


def _units(text: str, budget: int, slice_tokens: int) -> list[tuple[str, str]]:
    """``(piece, separator_before)`` units: paragraphs, or sentences for an oversized
    paragraph (and character slices for an oversized sentence)."""
    out: list[tuple[str, str]] = []
    for para in (p.strip() for p in _PARA.split(text)):
        if not para:
            continue
        if approx_tokens(para) <= budget:
            out.append((para, "\n\n"))
            continue
        first = True
        for sent in (s.strip() for s in _SENT.split(para)):
            if not sent:
                continue
            for piece in (
                _hard_split(sent, slice_tokens * 4)
                if approx_tokens(sent) > budget
                else [sent]
            ):
                out.append((piece, "\n\n" if first else " "))
                first = False
    return out


def _render(units: list[tuple[str, str]]) -> str:
    return "".join((sep if i else "") + piece for i, (piece, sep) in enumerate(units))


def _tail(units: list[tuple[str, str]], overlap_tokens: int) -> list[tuple[str, str]]:
    """Trailing units totalling at most ``overlap_tokens``. Whole units are taken while they
    fit; the first unit that does not fit contributes its trailing sentences, or, failing
    that, a trailing character slice starting at a word boundary."""
    tail: list[tuple[str, str]] = []
    if overlap_tokens <= 0:
        return tail
    for piece, sep in reversed(units):
        if approx_tokens(_render([(piece, sep), *tail])) <= overlap_tokens:
            tail.insert(0, (piece, sep))
            continue
        sents = [x for x in _SENT.split(piece) if x]
        if len(sents) > 1:
            for sent in reversed(sents):
                if approx_tokens(_render([(sent, " "), *tail])) > overlap_tokens:
                    break
                tail.insert(0, (sent, " "))
        if not tail:
            n = max(1, overlap_tokens * 4 - 1)
            cut = piece[-n:]
            if len(cut) < len(piece):
                _, _, rest = cut.partition(" ")
                cut = rest or cut
            tail.insert(0, (cut.lstrip(), " "))
        break
    return tail


def chunk_advisory(
    adv: Advisory, target_tokens: int = 800, overlap_tokens: int = 100
) -> list[Chunk]:
    """Pack paragraphs per section up to ``target_tokens`` (prefix included); the tail of
    a full chunk (at most ``overlap_tokens``) opens the next chunk of the same section."""
    doc_uid = f"doc:{adv.doc_id}"
    chunks: list[Chunk] = []

    def emit(heading: str, prefix: str, units: list[tuple[str, str]]) -> None:
        text = prefix + _render(units)
        pos = len(chunks)
        chunks.append(
            Chunk(f"{doc_uid}#{pos}", doc_uid, pos, heading, text, approx_tokens(text))
        )

    for sec in adv.sections:
        prefix = f"[{adv.doc_id}] {sec.heading}\n"
        budget = max(1, target_tokens - approx_tokens(prefix) - 1)
        cur: list[tuple[str, str]] = []
        fresh = 0  # units in cur that are not overlap carry
        for unit in _units(sec.text, budget, max(1, budget - overlap_tokens)):
            if cur and approx_tokens(_render([*cur, unit])) > budget:
                if fresh:
                    emit(sec.heading, prefix, cur)
                tail = _tail(cur, overlap_tokens)
                while tail and approx_tokens(_render([*tail, unit])) > budget:
                    tail.pop(0)
                cur, fresh = tail, 0
            cur.append(unit)
            fresh += 1
        if fresh:
            emit(sec.heading, prefix, cur)
    return chunks


def corpus_batch(advs: list[Advisory], chunks: list[Chunk]) -> GraphBatch:
    b = GraphBatch()
    for adv in advs:
        b.nodes.append(
            NodeRow(
                "Document",
                f"doc:{adv.doc_id}",
                {
                    "title": adv.title,
                    "url": adv.url,
                    "published": adv.published.isoformat(),
                    "source_type": "cisa_advisory",
                    "gold_techniques": sorted(adv.gold_techniques),
                },
            )
        )
    prev: Chunk | None = None
    for c in chunks:
        b.nodes.append(
            NodeRow(
                "Chunk",
                c.uid,
                {
                    "text": c.text,
                    "heading": c.heading,
                    "position": c.position,
                    "token_count": c.token_count,
                    "doc_uid": c.doc_uid,
                },
            )
        )
        b.edges.append(
            EdgeRow("HAS_CHUNK", ("Document", c.doc_uid), ("Chunk", c.uid), "derived")
        )
        if prev is not None and prev.doc_uid == c.doc_uid:
            b.edges.append(
                EdgeRow("NEXT_CHUNK", ("Chunk", prev.uid), ("Chunk", c.uid), "derived")
            )
        prev = c
        for kind, ids in extract_ids(c.text).items():
            label = _MENTION_LABELS.get(kind)
            for i in sorted(ids) if label else ():
                b.edges.append(
                    EdgeRow("MENTIONS", ("Chunk", c.uid), (label, i), "regex")
                )
    return b


def run_corpus(
    settings: Settings,
    db: GraphDB,
    embedder: Embedder,
    *,
    max_n: int | None = None,
    urls: list[str] | None = None,
) -> dict:
    """Discover (or take ``urls``), fetch, parse, chunk, load, save gold, embed.
    A failing advisory is logged and skipped."""
    if urls is None:
        urls = cisa.discover_advisories(settings, max_n or settings.max_advisories)
    advs: list[Advisory] = []
    skipped = 0
    for url in urls:
        try:
            path = cisa.fetch_advisory(url, settings)
            advs.append(cisa.parse_advisory(path.read_text(encoding="utf-8"), url))
        except Exception as exc:  # noqa: BLE001  one bad advisory must not abort the run
            skipped += 1
            log.warning("skipping %s: %s", url, exc)
    batch = GraphBatch()
    for a in advs:  # per advisory so NEXT_CHUNK chains stay inside one document
        batch.extend(corpus_batch([a], chunk_advisory(a)))
    counts = load_batch(db, batch)

    rev_path = settings.data_dir / "processed" / "attack_revoked.json"
    revoked = (
        json.loads(rev_path.read_text(encoding="utf-8")) if rev_path.exists() else None
    )
    known = {r["uid"] for r in db.run("MATCH (t:Technique) RETURN t.uid AS uid")}
    cisa.save_gold(advs, settings, revoked=revoked, known=known)

    embedded = {label: embed_nodes(db, embedder, [label]) for label in EMBED_LABELS}
    return {
        "documents": counts.get("Document", 0),
        "chunks": counts.get("Chunk", 0),
        "mentions": counts.get("MENTIONS", 0),
        "embedded": embedded,
        "skipped": skipped,
    }
