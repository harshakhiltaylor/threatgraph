"""Hybrid retrieval: Lucene full-text (BM25) + vector search fused with RRF."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from src.graph.embeddings import vector_query
from src.schema import LABELS

if TYPE_CHECKING:
    from src.db import GraphDB
    from src.embed import Embedder

log = logging.getLogger(__name__)

FULLTEXT_INDEXES = frozenset({"entity_names", "chunk_text"})
_DESC_CAP = 300
# Deterministic primary-label choice, independent of the order of ``labels(n)``.
_LABEL_PRIORITY = tuple(sorted(LABELS))
_SPECIAL = set('+-!(){}[]^"~*?:\\/')
_BOOL = re.compile(r"\b(AND|OR|NOT)\b")

_PROPS = "n.uid AS uid, labels(n) AS labels, n.text AS text, n.name AS name, n.description AS description"
_FT_Q = (
    "CALL db.index.fulltext.queryNodes($index, $q, {limit: $k}) YIELD node AS n, score "
    f"RETURN {_PROPS}, score ORDER BY score DESC"
)
_HYDRATE_Q = f"MATCH (n:`{{label}}`) WHERE n.uid IN $uids RETURN {_PROPS}"


@dataclass(frozen=True)
class Hit:
    uid: str
    label: str
    text: str
    score: float
    source: str


def escape_lucene(q: str) -> str:
    """Make ``q`` safe for the Lucene parser: backslash-escape every operator character
    (``&&`` and ``||`` as pairs) and lowercase the bare words AND / OR / NOT."""
    q = _BOOL.sub(lambda m: m.group(1).lower(), q)
    out: list[str] = []
    i = 0
    while i < len(q):
        c = q[i]
        if c in "&|" and q[i : i + 2] == c * 2:
            out.append(f"\\{c}\\{c}")
            i += 2
            continue
        out.append(f"\\{c}" if c in _SPECIAL else c)
        i += 1
    return "".join(out)


def _row_hit(row: dict, score: float, source: str, label: str | None = None) -> Hit:
    if not label:
        have = set(row["labels"])
        label = next((x for x in _LABEL_PRIORITY if x in have), "")
        if not label:
            log.warning(
                "node %s has no whitelisted label: %s", row["uid"], row["labels"]
            )
    if label == "Chunk" or row.get("text") is not None:
        text = row.get("text") or ""
    else:
        text = f"{row.get('name') or ''}: {(row.get('description') or '')[:_DESC_CAP]}"
    return Hit(row["uid"], label, text, score, source)


def fulltext_search(
    db: GraphDB, query: str, index: Literal["entity_names", "chunk_text"], k: int = 20
) -> list[Hit]:
    """BM25 hits from a full-text index, best first. Blank queries return ``[]`` unqueried."""
    if index not in FULLTEXT_INDEXES:
        raise ValueError(f"unknown fulltext index: {index!r}")
    if not re.search(r"\w", query):  # blank or punctuation-only: nothing to match
        return []
    q = escape_lucene(query.strip())
    rows = db.run(_FT_Q, index=index, q=q, k=int(k))
    return [_row_hit(r, float(r["score"]), f"ft:{index}") for r in rows]


def vector_search(
    db: GraphDB, embedder: Embedder, query: str, index: str, k: int = 20
) -> list[Hit]:
    """Vector hits with ``score`` converted from Neo4j's ``(1+cos)/2`` to true cosine."""
    vec = embedder.embed([query])[0]
    return _vector_hits(db, vec, index, k)


def _vector_hits(db: GraphDB, vec, index: str, k: int) -> list[Hit]:
    pairs = vector_query(db, index, vec, k)  # validates index
    if not pairs:
        return []
    label = index.removesuffix("_emb")
    label = next(x for x in LABELS if x.lower() == label)
    rows = {
        r["uid"]: r
        for r in db.run(_HYDRATE_Q.format(label=label), uids=[u for u, _ in pairs])
    }
    # A uid from the index with no hydrated row (node deleted/relabelled between the two
    # queries) is dropped rather than returned without text.
    return [
        _row_hit(rows[u], 2 * s - 1, f"vec:{index}", label)
        for u, s in pairs
        if u in rows
    ]


def rrf(lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score = sum 1/(k + rank), rank from 1, deduped by uid.

    ``k`` is the RRF constant, not a cutoff. The first ``text`` and ``label`` seen win;
    ``source`` joins each distinct contributing source with ``+`` (e.g.
    ``ft:chunk_text+vec:chunk_emb``). Ties keep first-appearance order."""
    acc: dict[str, Hit] = {}
    for lst in lists:
        for rank, h in enumerate(lst, start=1):
            add = 1.0 / (k + rank)
            cur = acc.get(h.uid)
            if cur is None:
                acc[h.uid] = replace(h, score=add)
            else:
                srcs = cur.source.split("+")
                src = cur.source if h.source in srcs else f"{cur.source}+{h.source}"
                acc[h.uid] = replace(cur, score=cur.score + add, source=src)
    return sorted(acc.values(), key=lambda h: -h.score)  # sorted() is stable


def hybrid_chunks(
    db: GraphDB, embedder: Embedder, query: str, k: int = 30
) -> list[Hit]:
    """Top-``k`` chunks by RRF of full-text and vector search (each list fetches ``k``)."""
    lists = [
        fulltext_search(db, query, "chunk_text", k),
        vector_search(db, embedder, query, "chunk_emb", k),
    ]
    return rrf(lists)[:k]


def hybrid_entities(
    db: GraphDB, embedder: Embedder, query: str, k: int = 20
) -> list[Hit]:
    """Top-``k`` entities by RRF over name full-text and technique/actor/software vectors.
    The query is embedded once."""
    vec = embedder.embed([query])[0]
    lists = [fulltext_search(db, query, "entity_names", k)]
    lists += [
        _vector_hits(db, vec, idx, k)
        for idx in ("technique_emb", "threatactor_emb", "software_emb")
    ]
    return rrf(lists)[:k]
