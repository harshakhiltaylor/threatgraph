"""Personalized PageRank over an in-memory GDS projection of the entity graph.

The ``tg_ppr`` projection is built on first use and then reused, so it goes stale when
the graph changes: every pipeline that writes entities ends with ``drop_projection``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.graph import communities
from src.retrieve.facts import clamp_int
from src.schema import LABELS

if TYPE_CHECKING:
    from src.db import GraphDB

PROJECTION = "tg_ppr"
NODE_LABELS = (*communities.NODE_LABELS, "Mitigation", "Tactic", "Product", "Weakness")
REL_TYPES = (*communities.REL_TYPES, "MITIGATES", "IN_TACTIC", "AFFECTS", "HAS_WEAKNESS")
DAMPING = 0.85
_MAX_K = 1000

_PPR_Q = """
MATCH (s) WHERE s.uid IN $seeds AND any(l IN labels(s) WHERE l IN $scope)
WITH collect(s) AS src
WHERE size(src) > 0
CALL gds.pageRank.stream($g, {sourceNodes: src, dampingFactor: $damping})
YIELD nodeId, score
WITH gds.util.asNode(nodeId) AS n, score
WHERE score > 0 AND NOT n.uid IN $seeds AND any(l IN labels(n) WHERE l IN $targets)
RETURN n.uid AS uid, score
ORDER BY score DESC, uid
LIMIT $k
"""


def drop_projection(db: GraphDB) -> None:
    """Drop the ``tg_ppr`` projection; a no-op when there is none."""
    db.run("CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName", g=PROJECTION)


def _exists(db: GraphDB) -> bool:
    return db.run("CALL gds.graph.exists($g) YIELD exists RETURN exists", g=PROJECTION)[0][
        "exists"
    ]


def _ensure_projection(db: GraphDB) -> bool:
    """Project ``tg_ppr`` (undirected, unweighted) unless it exists. Only labels and
    relationship types present in the database are projected (GDS rejects absent ones).
    Returns False when there is nothing to project."""
    if _exists(db):
        return True
    # Constant identifiers from NODE_LABELS / REL_TYPES only, never user input.
    labels = [x for x in NODE_LABELS if db.run(f"MATCH (:`{x}`) RETURN 1 AS x LIMIT 1")]
    rels = [t for t in REL_TYPES if db.run(f"MATCH ()-[:`{t}`]->() RETURN 1 AS x LIMIT 1")]
    if not labels or not rels:
        return False
    db.run(
        "CALL gds.graph.project($g, $labels, $rels) YIELD graphName RETURN graphName",
        g=PROJECTION,
        labels=labels,
        rels={t: {"orientation": "UNDIRECTED"} for t in rels},
    )
    return True


def personalized_pagerank(
    db: GraphDB, seed_uids: list[str], *, target_labels: list[str], k: int = 20
) -> list[tuple[str, float]]:
    """Top-``k`` ``(uid, score)`` by PageRank personalised on ``seed_uids`` (damping 0.85),
    best first (ties by uid). Seeds and nodes without a ``target_labels`` label are
    excluded, as are zero scores. Seeds outside the projection are ignored; with none
    left the result is ``[]``. Raises ``ValueError`` for an empty or unknown label list."""
    targets = list(dict.fromkeys(target_labels))
    if not targets:
        raise ValueError("target_labels must not be empty")
    bad = [x for x in targets if x not in LABELS]
    if bad:
        raise ValueError(f"unknown target labels: {bad!r}")
    k = clamp_int(k, 0, _MAX_K)
    seeds = list(dict.fromkeys(u for u in seed_uids if isinstance(u, str)))
    if not seeds or not k or not _ensure_projection(db):
        return []
    rows = db.run(
        _PPR_Q,
        g=PROJECTION,
        seeds=seeds,
        scope=list(NODE_LABELS),
        targets=targets,
        damping=DAMPING,
        k=k,
    )
    return [(r["uid"], float(r["score"])) for r in rows]
