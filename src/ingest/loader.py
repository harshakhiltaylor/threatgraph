from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.schema import LABELS, REL_TYPES

if TYPE_CHECKING:
    from src.db import GraphDB

UNION_LIST_PROPS = {"aliases", "reported_descriptions"}
# Managed by the loader on edges; never accepted from caller props.
_EDGE_RESERVED = {"sources", "support_count", "confidence", "evidence", "authoritative"}

_NODE_Q = """
UNWIND $rows AS row
MERGE (n:`{label}` {{uid: row.uid}})
WITH n, row, properties(n) AS old
SET n += row.props
SET n.aliases = CASE WHEN row.aliases IS NULL THEN old.aliases
    ELSE coalesce(old.aliases, []) +
         [x IN row.aliases WHERE NOT x IN coalesce(old.aliases, [])] END
SET n.reported_descriptions = CASE WHEN row.reported_descriptions IS NULL
    THEN old.reported_descriptions
    ELSE coalesce(old.reported_descriptions, []) +
         [x IN row.reported_descriptions WHERE NOT x IN coalesce(old.reported_descriptions, [])]
    END
WITH n
SET n.aliases_text = CASE WHEN n.aliases IS NULL THEN n.aliases_text
    ELSE reduce(s = '', x IN n.aliases | s + CASE WHEN s = '' THEN '' ELSE ' | ' END + x) END
"""

# Existing edge: LLM writes only fill absent props (old values re-applied over new);
# support_count counts a new source or new evidence chunk; reload adds nothing.
_EDGE_Q = """
UNWIND $rows AS row
MATCH (a:`{src}` {{uid: row.src}})
MATCH (b:`{dst}` {{uid: row.dst}})
MERGE (a)-[r:`{type}`]->(b)
WITH r, row, properties(r) AS old
SET r += row.props
SET r += CASE WHEN old.sources IS NOT NULL AND row.source = 'llm' THEN old ELSE {{}} END
SET r.support_count = CASE
        WHEN old.sources IS NULL THEN 1
        WHEN NOT row.source IN old.sources
             OR any(c IN row.evidence WHERE NOT c IN old.evidence)
        THEN old.support_count + 1
        ELSE old.support_count END,
    r.sources = CASE
        WHEN old.sources IS NULL THEN [row.source]
        WHEN row.source IN old.sources THEN old.sources
        ELSE old.sources + [row.source] END,
    r.evidence = CASE WHEN old.sources IS NULL THEN row.evidence
        ELSE old.evidence + [c IN row.evidence WHERE NOT c IN old.evidence] END,
    r.confidence = CASE WHEN old.confidence IS NULL OR row.confidence > old.confidence
        THEN row.confidence ELSE old.confidence END,
    r.authoritative = coalesce(old.authoritative, false) OR row.source <> 'llm'
"""


def _validate(batch: GraphBatch) -> None:
    for n in batch.nodes:
        if n.label not in LABELS:
            raise ValueError(f"unknown label: {n.label!r}")
    for e in batch.edges:
        if e.type not in REL_TYPES:
            raise ValueError(f"unknown relationship type: {e.type!r}")
        for label, _ in (e.src, e.dst):
            if label not in LABELS:
                raise ValueError(f"unknown label: {label!r}")


def _dedup(xs) -> list:
    return list(dict.fromkeys(xs))


def _node_row(n: NodeRow) -> dict:
    row: dict = {"uid": n.uid, "props": {}, "aliases": None, "reported_descriptions": None}
    for k, v in n.props.items():
        if k.startswith("_") or k == "uid":
            continue
        if k in UNION_LIST_PROPS:
            row[k] = _dedup(v)
        elif k == "aliases_text":
            continue
        else:
            row["props"][k] = v
    return row


def _edge_row(e: EdgeRow) -> dict:
    props = {k: v for k, v in e.props.items() if not k.startswith("_") and k not in _EDGE_RESERVED}
    return {
        "src": e.src[1],
        "dst": e.dst[1],
        "source": e.source,
        "props": props,
        "confidence": float(e.confidence),
        "evidence": _dedup(e.evidence),
    }


def _chunks(rows: list, size: int):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def load_batch(db: GraphDB, batch: GraphBatch, chunk_size: int = 1000) -> dict[str, int]:
    _validate(batch)
    nodes: dict[str, list[dict]] = defaultdict(list)
    for n in batch.nodes:
        nodes[n.label].append(_node_row(n))
    edges: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for e in batch.edges:
        edges[(e.type, e.src[0], e.dst[0])].append(_edge_row(e))

    counts: dict[str, int] = {}
    for label, rows in nodes.items():
        q = _NODE_Q.format(label=label)
        for part in _chunks(rows, chunk_size):
            db.run(q, rows=part)
        counts[label] = len(rows)
    for (typ, src, dst), rows in edges.items():
        q = _EDGE_Q.format(type=typ, src=src, dst=dst)
        for part in _chunks(rows, chunk_size):
            db.run(q, rows=part)
        counts[typ] = counts.get(typ, 0) + len(rows)
    return counts
