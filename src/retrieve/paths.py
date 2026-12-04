"""Shortest connection paths between two entities, as chains of facts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.retrieve.facts import (
    Fact,
    clamp_int,
    degree_expr,
    edge_fact,
    edge_projection,
    non_entity,
)

if TYPE_CHECKING:
    from src.db import GraphDB

MAX_HOPS = 6
_MAX_PATHS = 100

# __HOPS__ becomes an int from clamp_int: the only value interpolated into the pattern.
_PATHS_Q = f"""
MATCH (a) WHERE a.uid = $a AND NOT {non_entity("a")}
MATCH (b) WHERE b.uid = $b AND NOT {non_entity("b")} AND b <> a
MATCH p = allShortestPaths((a)-[*..__HOPS__]-(b))
WHERE all(n IN nodes(p) WHERE NOT {non_entity("n")})
WITH p ORDER BY [n IN nodes(p) | n.uid]
LIMIT $limit
RETURN [r IN relationships(p) | {edge_projection("r")}] AS edges,
       [m IN tail(nodes(p)) | {degree_expr("m")}] AS degs
"""


def connection_paths(
    db: GraphDB, a_uid: str, b_uid: str, *, max_hops: int = 5, limit: int = 3
) -> list[list[Fact]]:
    """Up to ``limit`` shortest paths (``allShortestPaths``, ``max_hops`` clamped to 1..6)
    from ``a_uid`` to ``b_uid`` that avoid Document, Chunk and Community nodes, ordered by
    their node uids. Each path is its edges as facts, in walk order, each fact keeping the
    edge's own direction. ``[]`` when either end is unknown or there is no such path."""
    hops = clamp_int(max_hops, 1, MAX_HOPS)
    limit = clamp_int(limit, 0, _MAX_PATHS)
    if not limit or a_uid == b_uid:
        return []
    query = _PATHS_Q.replace("__HOPS__", str(hops))
    rows = db.run_read(query, a=a_uid, b=b_uid, limit=limit)
    return [[edge_fact(e, d) for e, d in zip(r["edges"], r["degs"])] for r in rows]
