"""Shortest connection paths between two entities, as chains of facts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.retrieve.facts import (
    Fact,
    clamp_int,
    degree_expr,
    edge_fact,
    edge_projection,
    match_uids,
    non_entity,
)

if TYPE_CHECKING:
    from src.db import GraphDB

MAX_HOPS = 6
_MAX_PATHS = 100
_OVERSAMPLE = 10  # paths enumerated per path returned, before the deterministic sort

# Endpoints resolve by uid seeks over the entity labels (lexical and community nodes can
# never be endpoints). The node predicate sits in the allShortestPaths WHERE, which the
# planner evaluates inside the search (a single ShortestPath operator, no Filter above it):
# when the only short route runs through a Chunk or Community, the longer entity-only
# route is found instead. The inner LIMIT bounds enumeration before the sort.
# __HOPS__ becomes an int from clamp_int: the only value interpolated into the pattern.
_PATHS_Q = f"""
{match_uids("a", "[$a]")}
{match_uids("b", "[$b]")}
WITH a, b WHERE a <> b
CALL (a, b) {{
  MATCH p = allShortestPaths((a)-[*..__HOPS__]-(b))
  WHERE all(n IN nodes(p) WHERE NOT {non_entity("n")})
  RETURN p LIMIT $cap
}}
WITH p ORDER BY [n IN nodes(p) | n.uid]
LIMIT $limit
RETURN [r IN relationships(p) | {edge_projection("r")}] AS edges,
       [m IN tail(nodes(p)) | {degree_expr("m")}] AS degs
"""


def connection_paths(
    db: GraphDB, a_uid: str, b_uid: str, *, max_hops: int = 5, limit: int = 3
) -> list[list[Fact]]:
    """Up to ``limit`` shortest paths (``allShortestPaths``, ``max_hops`` clamped to 1..6)
    from ``a_uid`` to ``b_uid`` that avoid Document, Chunk and Community nodes. At most
    ``10 * limit`` paths are enumerated; those are ordered by their node uids and the first
    ``limit`` kept. Each path is its edges as facts, in walk order, each fact keeping the
    edge's own direction. ``[]`` when either end is unknown or there is no such path."""
    hops = clamp_int(max_hops, 1, MAX_HOPS)
    limit = clamp_int(limit, 0, _MAX_PATHS)
    if not limit or a_uid == b_uid:
        return []
    query = _PATHS_Q.replace("__HOPS__", str(hops))
    rows = db.run_read(query, a=a_uid, b=b_uid, limit=limit, cap=limit * _OVERSAMPLE)
    return [[edge_fact(e, d) for e, d in zip(r["edges"], r["degs"])] for r in rows]
