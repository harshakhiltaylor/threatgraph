"""Personalized PageRank over the ``tg_ppr`` GDS projection.

The projection lifecycle lives in ``src.graph.projections`` (re-exported here). Contract:
callers that write entities must call ``drop_projection`` when done; if one does not, a
stale projection self-heals the first time a seed is missing from it (drop, rebuild,
retry once).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neo4j.exceptions import ClientError

from src.graph import projections
from src.graph.projections import drop_projection, ensure_ppr_projection
from src.retrieve.facts import clamp_int, match_uids
from src.schema import LABELS

if TYPE_CHECKING:
    from src.db import GraphDB

__all__ = [
    "DAMPING",
    "NODE_LABELS",
    "PROJECTION",
    "REL_TYPES",
    "drop_projection",
    "personalized_pagerank",
]

PROJECTION = projections.PPR_PROJECTION
NODE_LABELS = projections.PPR_NODE_LABELS
REL_TYPES = projections.PPR_REL_TYPES
DAMPING = 0.85
_MAX_K = 1000
_MISSING_SEED = "do not exist in the in-memory graph"  # GDS: sourceNodes not projected

# Seeds resolve by uid seeks over the projection's label scope only, so an out-of-scope
# seed (e.g. an Asset) is ignored rather than passed to GDS.
_PPR_Q = f"""
{match_uids("s", "$seeds", NODE_LABELS)}
WITH collect(s) AS src
WHERE size(src) > 0
CALL gds.pageRank.stream($g, {{sourceNodes: src, dampingFactor: $damping}})
YIELD nodeId, score
WITH gds.util.asNode(nodeId) AS n, score
WHERE score > 0 AND NOT n.uid IN $seeds AND any(l IN labels(n) WHERE l IN $targets)
RETURN n.uid AS uid, score
ORDER BY score DESC, uid
LIMIT $k
"""


def personalized_pagerank(
    db: GraphDB, seed_uids: list[str], *, target_labels: list[str], k: int = 20
) -> list[tuple[str, float]]:
    """Top-``k`` ``(uid, score)`` by PageRank personalised on ``seed_uids`` (damping 0.85),
    best first (ties by uid). Seeds and nodes without a ``target_labels`` label are
    excluded, as are zero scores. Seeds outside the projection scope (``NODE_LABELS``) are
    ignored; with none left the result is ``[]``. A seed the existing projection lacks
    (graph written since it was built) triggers one drop-rebuild-retry. Raises
    ``ValueError`` for an empty or unknown label list."""
    targets = list(dict.fromkeys(target_labels))
    if not targets:
        raise ValueError("target_labels must not be empty")
    bad = [x for x in targets if x not in LABELS]
    if bad:
        raise ValueError(f"unknown target labels: {bad!r}")
    k = clamp_int(k, 0, _MAX_K)
    seeds = list(dict.fromkeys(u for u in seed_uids if isinstance(u, str)))
    if not seeds or not k or not ensure_ppr_projection(db):
        return []
    params = {
        "g": PROJECTION,
        "seeds": seeds,
        "targets": targets,
        "damping": DAMPING,
        "k": k,
    }
    try:
        rows = db.run(_PPR_Q, **params)
    except ClientError as e:
        if _MISSING_SEED not in str(e):
            raise
        drop_projection(db)
        if not ensure_ppr_projection(db):
            return []
        rows = db.run(_PPR_Q, **params)
    return [(r["uid"], float(r["score"])) for r in rows]
