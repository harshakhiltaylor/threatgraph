"""Hierarchical Leiden communities (GDS) materialised as ``Community`` nodes.

GDS 2.13 ``gds.leiden.write`` with ``includeIntermediateCommunities: true`` writes a
``LIST<INTEGER>`` per node, one id per level, ordered fine to coarse (index 0 is the
finest partition, the last entry is the final one). Level ``L`` here is that index.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.db import GraphDB

log = logging.getLogger(__name__)

PROJECTION = "tg_communities"
NODE_LABELS = ("ThreatActor", "Software", "Technique", "Vulnerability", "Campaign")
REL_TYPES = ("USES", "EXPLOITS", "ENABLES", "ATTRIBUTED_TO")
WEIGHT = "support_count"
_PROP = "_leiden"
_CHUNK = 1000
_EDGE_PROPS = (
    "{sources: ['derived'], authoritative: true, confidence: 1.0, support_count: 1}"
)
_SCOPE = "|".join(f"`{x}`" for x in NODE_LABELS)  # constant identifiers, no user input

_CREATE_COMMUNITIES = """
UNWIND $rows AS row
CREATE (c:Community {uid: row.uid, level: row.level, community_id: row.cid, size: row.size})
"""
_CREATE_MEMBERSHIP = f"""
UNWIND $rows AS row
MATCH (m) WHERE elementId(m) = row.eid
MATCH (c:Community {{uid: row.cu}})
CREATE (m)-[:IN_COMMUNITY {_EDGE_PROPS}]->(c)
"""
_CREATE_PARENTS = f"""
UNWIND $rows AS row
MATCH (p:Community {{uid: row.parent}})
MATCH (c:Community {{uid: row.child}})
CREATE (p)-[:PARENT_OF {_EDGE_PROPS}]->(c)
"""


def _exists(db: GraphDB, pattern: str) -> bool:
    return bool(db.run(f"MATCH {pattern} RETURN 1 AS x LIMIT 1"))


def _drop_projection(db: GraphDB) -> None:
    db.run(
        "CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName", g=PROJECTION
    )


def _clear_communities(db: GraphDB) -> None:
    db.run(
        "MATCH (c:Community) CALL (c) { DETACH DELETE c } IN TRANSACTIONS OF 1000 ROWS"
    )


def _chunks(rows: list, size: int = _CHUNK):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def detect_communities(
    db: GraphDB, *, max_levels: int = 3, seed: int = 42
) -> dict[int, int]:
    """Run hierarchical Leiden over the entity graph and rebuild every ``Community`` node.

    Returns ``{level: community count}``. Communities of one node (isolated or unconnected
    members) are not materialised. Levels ``>= max_levels`` are dropped.
    """
    labels = [x for x in NODE_LABELS if _exists(db, f"(:`{x}`)")]
    rels = [t for t in REL_TYPES if _exists(db, f"()-[:`{t}`]->()")]
    if not labels or not rels:
        _clear_communities(db)
        return {}
    _drop_projection(db)  # left over from a crashed run
    try:
        db.run(
            "CALL gds.graph.project($g, $labels, $rels) YIELD graphName RETURN graphName",
            g=PROJECTION,
            labels=labels,
            rels={
                t: {
                    "orientation": "UNDIRECTED",
                    "properties": {WEIGHT: {"property": WEIGHT, "defaultValue": 1.0}},
                }
                for t in rels
            },
        )
        res = db.run(
            "CALL gds.leiden.write($g, {writeProperty: $prop, includeIntermediateCommunities: true, "
            "randomSeed: $seed, concurrency: 1, relationshipWeightProperty: $w}) "
            "YIELD ranLevels, communityCount RETURN ranLevels, communityCount",
            g=PROJECTION,
            prop=_PROP,
            seed=seed,
            w=WEIGHT,
        )[0]
        log.info(
            "leiden: %d levels, %d final communities",
            res["ranLevels"],
            res["communityCount"],
        )
        rows = db.run(
            f"MATCH (n:{_SCOPE}) WHERE n.{_PROP} IS NOT NULL "
            f"RETURN elementId(n) AS eid, n.{_PROP} AS ids"
        )
    finally:
        _cleanup(db)
    # Only after a successful Leiden run: a failure above keeps the old communities.
    _clear_communities(db)
    return _materialise(db, rows, max_levels)


def _cleanup(db: GraphDB) -> None:
    """Drop the projection and remove ``_leiden``; each step runs and logs its own failure,
    so neither masks an error already propagating nor skips the other."""
    try:
        _drop_projection(db)
    except Exception:
        log.exception("could not drop GDS projection %s", PROJECTION)
    try:
        db.run(
            f"MATCH (n:{_SCOPE}) WHERE n.{_PROP} IS NOT NULL "
            f"CALL (n) {{ REMOVE n.{_PROP} }} IN TRANSACTIONS OF 1000 ROWS"
        )
    except Exception:
        log.exception("could not remove %s from community members", _PROP)


def _materialise(db: GraphDB, rows: list[dict], max_levels: int) -> dict[int, int]:
    members: dict[tuple[int, int], list[str]] = defaultdict(list)
    parent: dict[tuple[int, int], int] = {}
    for r in rows:
        ids = list(r["ids"])[:max_levels]
        for level, cid in enumerate(ids):
            members[(level, cid)].append(r["eid"])
            if level + 1 < len(ids):
                # Leiden levels nest: one parent each
                parent[(level, cid)] = ids[level + 1]
    keep = {k: v for k, v in members.items() if len(v) >= 2}

    def uid(level: int, cid: int) -> str:
        return f"c:{level}:{cid}"

    communities = [
        {"uid": uid(lv, cid), "level": lv, "cid": cid, "size": len(ms)}
        for (lv, cid), ms in sorted(keep.items())
    ]
    membership = [
        {"eid": e, "cu": uid(lv, cid)}
        for (lv, cid), ms in sorted(keep.items())
        for e in ms
    ]
    parents = [
        {"parent": uid(lv + 1, parent[(lv, cid)]), "child": uid(lv, cid)}
        for (lv, cid) in sorted(keep)
        if (lv, cid) in parent and (lv + 1, parent[(lv, cid)]) in keep
    ]
    for q, data in (
        (_CREATE_COMMUNITIES, communities),
        (_CREATE_MEMBERSHIP, membership),
        (_CREATE_PARENTS, parents),
    ):
        for part in _chunks(data):
            db.run(q, rows=part)
    counts: dict[int, int] = defaultdict(int)
    for c in communities:
        counts[c["level"]] += 1
    log.info("communities per level: %s", dict(counts))
    return dict(sorted(counts.items()))
