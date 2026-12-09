"""Node embedding text, batch embedding into Neo4j, and the single vector-index query."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.schema import LABELS, VECTOR_LABELS

if TYPE_CHECKING:
    from src.db import GraphDB
    from src.embed import Embedder

log = logging.getLogger(__name__)

VECTOR_INDEXES = frozenset(f"{label.lower()}_emb" for label in VECTOR_LABELS)
_DESC_CAP = 1500
_PROCEDURES = 3

_TECHNIQUE_Q = """
MATCH (n:Technique) WHERE ($all OR n.embedding IS NULL) AND n.uid > $after
WITH n ORDER BY n.uid LIMIT $batch
RETURN n.uid AS uid, n {.*, embedding: null} AS props,
  [(n)<-[u:USES]-() WHERE u.procedure IS NOT NULL AND trim(u.procedure) <> '' | u.procedure][..3]
  AS procedures
"""
_NODE_Q = """
MATCH (n:`{label}`) WHERE ($all OR n.embedding IS NULL) AND n.uid > $after
WITH n ORDER BY n.uid LIMIT $batch
RETURN n.uid AS uid, n {{.*, embedding: null}} AS props
"""
_WRITE_Q = """
UNWIND $rows AS row
MATCH (n:`{label}` {{uid: row.uid}})
SET n.embedding = row.vec
"""


def _s(v) -> str:
    return v.strip() if isinstance(v, str) else ""


def _join(parts) -> str:
    return "\n".join(p for p in parts if p)


def _reported(props: dict) -> str:
    summary = _s(props.get("reported_summary"))
    if summary:
        return summary
    for d in props.get("reported_descriptions") or []:
        if _s(d):
            return _s(d)
    return ""


def embedding_text(label: str, props: dict) -> str:
    """Text to embed for a node. Technique procedures arrive as the injected
    ``_procedures`` prop (they live on USES edges; ``embed_nodes`` reads them)."""
    if label == "Technique":
        procs = [p for p in (_s(x) for x in props.get("_procedures") or []) if p][
            :_PROCEDURES
        ]
        return _join(
            [_s(props.get("name")), _s(props.get("description"))[:_DESC_CAP], *procs]
        )
    if label in ("ThreatActor", "Software"):
        return _join(
            [
                _s(props.get("name")),
                ", ".join(a for a in props.get("aliases") or [] if _s(a)),
                _s(props.get("description"))[:_DESC_CAP],
                _reported(props),
            ]
        )
    if label == "Vulnerability":
        return _join(
            [
                _s(props.get("uid")),
                _s(props.get("kev_name")),
                _s(props.get("description")),
            ]
        )
    if label == "Chunk":
        return _s(props.get("text"))
    if label == "Community":
        return _join([_s(props.get("title")), _s(props.get("summary"))])
    return _s(props.get("name"))


def embed_nodes(
    db: GraphDB,
    embedder: Embedder,
    labels: list[str],
    batch: int = 64,
    only_missing: bool = True,
) -> int:
    """Embed nodes of ``labels`` in uid-ordered batches and store ``embedding``. With
    ``only_missing`` only nodes lacking one are touched. Returns nodes written."""
    for label in labels:
        if label not in LABELS:
            raise ValueError(f"unknown label: {label!r}")
    total = 0
    for label in labels:
        q = _TECHNIQUE_Q if label == "Technique" else _NODE_Q.format(label=label)
        after = ""
        while True:
            rows = db.run(q, all=not only_missing, after=after, batch=batch)
            if not rows:
                break
            texts = []
            for r in rows:
                props = dict(r["props"])
                if label == "Technique":
                    props["_procedures"] = r["procedures"]
                texts.append(embedding_text(label, props))
            vecs = embedder.embed(texts)
            db.run(
                _WRITE_Q.format(label=label),
                rows=[{"uid": r["uid"], "vec": v.tolist()} for r, v in zip(rows, vecs)],
            )
            total += len(rows)
            after = rows[-1]["uid"]
            if len(rows) < batch:
                break
        log.info("embedded %s nodes up to %s", label, total)
    return total


def vector_query(db: GraphDB, index: str, vector, k: int) -> list[tuple[str, float]]:
    """Top-``k`` ``(uid, raw index score)`` from one of the six vector indexes, best first.

    The score is Neo4j's raw cosine-index score, ``(1 + cos) / 2`` in [0, 1], not cosine;
    convert with ``2 * s - 1``."""
    if index not in VECTOR_INDEXES:
        raise ValueError(f"unknown vector index: {index!r}")
    v = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    rows = db.run(
        "CALL db.index.vector.queryNodes($index, $k, $v) YIELD node, score "
        "RETURN node.uid AS uid, score ORDER BY score DESC",
        index=index,
        k=int(k),
        v=v,
    )
    return [(r["uid"], float(r["score"])) for r in rows]
