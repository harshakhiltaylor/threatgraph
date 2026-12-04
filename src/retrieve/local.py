"""Local graph expansion around seed entities (1-hop, then 2-hop from the best neighbours)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.retrieve.facts import (
    Fact,
    GraphContext,
    clamp_int,
    degree_expr,
    edge_fact,
    edge_key,
    edge_projection,
    non_entity,
)

if TYPE_CHECKING:
    from src.db import GraphDB

MAX_CHUNKS = 8
_MAX = 10_000

_SEEDS_Q = f"""
MATCH (s) WHERE s.uid IN $seeds AND NOT {non_entity("s")}
RETURN s.uid AS uid
"""
# Every entity edge of the given nodes, with the degree of the node at the far end.
_EDGES_Q = f"""
MATCH (s) WHERE s.uid IN $uids
MATCH (s)-[r]-(m) WHERE NOT {non_entity("m")}
RETURN {edge_projection("r")} AS e, m.uid AS nb, {degree_expr("m")} AS deg
"""
_MENTIONS_Q = """
MATCH (c:Chunk)-[:MENTIONS]->(s) WHERE s.uid IN $seeds
RETURN DISTINCT c.uid AS uid ORDER BY uid LIMIT $n
"""
_COMMUNITIES_Q = """
MATCH (s)-[:IN_COMMUNITY]->(c:Community) WHERE s.uid IN $seeds AND c.level = 0
RETURN DISTINCT c.uid AS uid ORDER BY uid
"""


def _rank(facts: dict[tuple[str, str, str], Fact]) -> list[tuple[str, str, str]]:
    return sorted(facts, key=lambda k: (-facts[k].score, k))


def _collect(rows: list[dict], skip: set[tuple[str, str, str]]):
    """Best-scoring ``Fact`` per (src, type, dst) not in ``skip``, its evidence, and the
    best score reaching each far-end node."""
    facts: dict[tuple[str, str, str], Fact] = {}
    evidence: dict[tuple[str, str, str], list[str]] = {}
    reach: dict[str, float] = {}
    for row in rows:
        e = row["e"]
        key = edge_key(e)
        if key in skip:
            continue
        f = edge_fact(e, row["deg"])
        if key not in facts or f.score > facts[key].score:
            facts[key] = f
        evidence[key] = list(e["evidence"])
        reach[row["nb"]] = max(reach.get(row["nb"], f.score), f.score)
    return facts, evidence, reach


def local_context(
    db: GraphDB,
    seed_uids: list[str],
    *,
    hops: int = 2,
    max_neighbors: int = 15,
    max_facts: int = 80,
) -> GraphContext:
    """Facts around ``seed_uids``: every entity edge of the seeds (1-hop), then, if
    ``hops`` is 2, the edges of the ``max_neighbors`` best neighbours. Neighbours and facts
    rank by ``confidence * support_count / log(2 + degree)`` of the node reached. Facts
    are deduped by (src, type, dst); all 1-hop facts precede 2-hop ones and the total is
    capped at ``max_facts``. Lexical and community nodes are never expanded.

    ``chunk_uids``: up to 8, edge ``evidence`` of the kept facts first, then chunks that
    MENTION a seed. ``community_uids``: the seeds' level-0 communities. Unknown seeds give
    an empty context."""
    hops = clamp_int(hops, 1, 2)
    max_neighbors = clamp_int(max_neighbors, 0, _MAX)
    max_facts = clamp_int(max_facts, 0, _MAX)
    wanted = list(dict.fromkeys(u for u in seed_uids if isinstance(u, str)))
    seeds = [r["uid"] for r in db.run_read(_SEEDS_Q, seeds=wanted)] if wanted else []
    if not seeds:
        return GraphContext([], [], [])
    seed_set = set(seeds)

    one, evidence, reach = _collect(db.run_read(_EDGES_Q, uids=seeds), set())
    ordered = _rank(one)
    if hops == 2 and max_neighbors and len(ordered) < max_facts:
        top = sorted((u for u in reach if u not in seed_set), key=lambda u: (-reach[u], u))
        top = top[:max_neighbors]
        if top:
            two, ev2, _ = _collect(db.run_read(_EDGES_Q, uids=top), set(one))
            evidence.update(ev2)
            ordered += _rank(two)
            one.update(two)
    kept = ordered[:max_facts]

    chunks: list[str] = []
    for key in kept:
        chunks.extend(evidence.get(key, []))
    chunks.extend(r["uid"] for r in db.run_read(_MENTIONS_Q, seeds=seeds, n=MAX_CHUNKS))
    return GraphContext(
        facts=[one[k] for k in kept],
        chunk_uids=list(dict.fromkeys(chunks))[:MAX_CHUNKS],
        community_uids=[r["uid"] for r in db.run_read(_COMMUNITIES_Q, seeds=seeds)],
    )
