"""Graph features computed in Cypher: node degree and actor similarity."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.db import GraphDB

# Lexical (Document, Chunk) and Community nodes are not entities: they get no degree and
# their edges (HAS_CHUNK, NEXT_CHUNK, MENTIONS, DESCRIBES, IN_COMMUNITY, PARENT_OF) do not count.
_NON_ENTITY = "n:Document OR n:Chunk OR n:Community"
_NON_ENTITY_M = "m:Document OR m:Chunk OR m:Community"


def set_degree(db: GraphDB) -> int:
    """Set ``degree`` (relationships to other entity nodes, either direction) on every
    non-lexical, non-community node. Returns the number of nodes written."""
    db.run(
        f"MATCH (n) WHERE NOT ({_NON_ENTITY}) "
        "CALL (n) { "
        f"  SET n.degree = COUNT {{ (n)--(m) WHERE NOT ({_NON_ENTITY_M}) }} "
        "} IN TRANSACTIONS OF 1000 ROWS"
    )
    return db.run(f"MATCH (n) WHERE NOT ({_NON_ENTITY}) RETURN count(n) AS c")[0]["c"]


def similar_actors(db: GraphDB, actor_uid: str, k: int = 5) -> list[tuple[str, float]]:
    """Top-``k`` other ThreatActors by Jaccard similarity of their ``USES -> Technique``
    sets, best first (ties by uid). Actors sharing no technique are not returned."""
    rows = db.run_read(
        """
        MATCH (a:ThreatActor {uid: $uid})
        OPTIONAL MATCH (a)-[:USES]->(ta:Technique)
        WITH a, count(DISTINCT ta) AS na
        MATCH (a)-[:USES]->(t:Technique)<-[:USES]-(b:ThreatActor)
        WHERE b <> a
        WITH b, na, count(DISTINCT t) AS inter
        CALL (b) {
          MATCH (b)-[:USES]->(tb:Technique)
          RETURN count(DISTINCT tb) AS nb
        }
        WITH b, inter, na + nb - inter AS uni
        RETURN b.uid AS uid, toFloat(inter) / uni AS score
        ORDER BY score DESC, uid
        LIMIT $k
        """,
        uid=actor_uid,
        k=int(k),
    )
    return [(r["uid"], float(r["score"])) for r in rows]
