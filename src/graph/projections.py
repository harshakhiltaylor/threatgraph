"""Lifecycle of the ``tg_ppr`` GDS projection used by Personalized PageRank.

The projection is built on first use and then reused, so it is a snapshot. Contract:

- every pipeline that writes entities (``run_extraction``, ``run_enrich``, ``run_update``)
  calls ``drop_projection`` at the end, so the next query rebuilds it;
- if a write slips past that, ``retrieve.ppr`` self-heals: a seed missing from the
  snapshot makes it drop, rebuild and retry once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.graph import communities

if TYPE_CHECKING:
    from src.db import GraphDB

PPR_PROJECTION = "tg_ppr"
PPR_NODE_LABELS = (
    *communities.NODE_LABELS,
    "Mitigation",
    "Tactic",
    "Product",
    "Weakness",
)
PPR_REL_TYPES = (
    *communities.REL_TYPES,
    "MITIGATES",
    "IN_TACTIC",
    "AFFECTS",
    "HAS_WEAKNESS",
)


def projection_exists(db: GraphDB, name: str = PPR_PROJECTION) -> bool:
    rows = db.run("CALL gds.graph.exists($g) YIELD exists RETURN exists", g=name)
    return bool(rows[0]["exists"])


def drop_projection(db: GraphDB, name: str = PPR_PROJECTION) -> None:
    """Drop projection ``name`` (default ``tg_ppr``); a no-op when there is none."""
    db.run("CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName", g=name)


def ensure_ppr_projection(db: GraphDB) -> bool:
    """Project ``tg_ppr`` (undirected, unweighted) unless it exists. Only labels and
    relationship types present in the database are projected (GDS rejects absent ones).
    Returns False when there is nothing to project."""
    if projection_exists(db):
        return True
    # Constant identifiers from PPR_NODE_LABELS / PPR_REL_TYPES only, never user input.
    labels = [
        x for x in PPR_NODE_LABELS if db.run(f"MATCH (:`{x}`) RETURN 1 AS x LIMIT 1")
    ]
    rels = [
        t
        for t in PPR_REL_TYPES
        if db.run(f"MATCH ()-[:`{t}`]->() RETURN 1 AS x LIMIT 1")
    ]
    if not labels or not rels:
        return False
    db.run(
        "CALL gds.graph.project($g, $labels, $rels) YIELD graphName RETURN graphName",
        g=PPR_PROJECTION,
        labels=labels,
        rels={t: {"orientation": "UNDIRECTED"} for t in rels},
    )
    return True
