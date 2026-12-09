"""Parameterised Cypher templates for the structured question types.

``exposure`` extends the "are we exposed?" query of the Phase 3 research doc
(``docs/03-threatgraph-research.md`` §4.5) to this schema: nodes keyed on ``uid``,
``Vulnerability.in_kev`` / ``ransomware_use`` as booleans, technique context through the
CTID ``ENABLES`` edges, plus optional actor, sector and EPSS filters.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.retrieve.facts import Fact, clamp_int, node_text

if TYPE_CHECKING:
    from src.db import GraphDB

_MAX_ROWS = 1000

_EXPOSURE_Q = """
MATCH (a:Asset)-[:RUNS]->(p:Product)<-[:AFFECTS]-(v:Vulnerability)
WHERE v.in_kev = true AND ($min_epss IS NULL OR coalesce(v.epss, 0.0) >= $min_epss)
OPTIONAL MATCH (actor:ThreatActor)-[:EXPLOITS]->(v)
WHERE ($actors IS NULL OR actor.uid IN $actors)
  AND ($sector IS NULL OR EXISTS { (actor)-[:TARGETS]->(:Sector {uid: $sector}) })
WITH a, p, v, collect(DISTINCT actor.uid) AS actors
WHERE ($actors IS NULL AND $sector IS NULL) OR size(actors) > 0
OPTIONAL MATCH (v)-[:ENABLES]->(t:Technique)
WITH a, p, v, actors, collect(DISTINCT t.uid) AS techniques
OPTIONAL MATCH (m:Mitigation)-[:MITIGATES]->(mt:Technique) WHERE mt.uid IN techniques
WITH a, p, v, actors, techniques, collect(DISTINCT m.uid) AS mitigations
RETURN a.uid AS asset, a.criticality AS criticality, p.uid AS product, v.uid AS cve,
       v.epss AS epss, coalesce(v.ransomware_use, false) AS ransomware,
       actors, techniques, mitigations
ORDER BY ransomware DESC, coalesce(epss, -1.0) DESC, cve, asset
LIMIT $limit
"""

_PROFILE_Q = """
MATCH (a:ThreatActor {uid: $uid})
RETURN {uid: a.uid, name: a.name} AS actor,
       coalesce(a.aliases, []) AS aliases,
       COLLECT { MATCH (a)-[r:ORIGINATES_FROM|TARGETS]->(c:Country)
                 RETURN DISTINCT {uid: c.uid, name: c.name, relation: type(r)} } AS countries,
       COLLECT { MATCH (a)-[:TARGETS]->(s:Sector)
                 RETURN DISTINCT {uid: s.uid, name: s.name} } AS sectors,
       COLLECT { MATCH (a)-[:USES]->(t:Technique)
                 RETURN DISTINCT {uid: t.uid, name: t.name} } AS techniques,
       COLLECT { MATCH (a)-[:USES]->(s:Software)
                 RETURN DISTINCT {uid: s.uid, name: s.name} } AS software,
       COLLECT { MATCH (a)-[:EXPLOITS]->(v:Vulnerability)
                 RETURN DISTINCT {uid: v.uid, name: v.name} } AS cves,
       COLLECT { MATCH (c:Campaign)-[:ATTRIBUTED_TO]->(a)
                 RETURN DISTINCT {uid: c.uid, name: c.name} } AS campaigns,
       COLLECT { MATCH (d:Document)-[:DESCRIBES]->(a) RETURN {uid: d.uid, name: d.title}
                 UNION
                 MATCH (d:Document)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(a)
                 RETURN {uid: d.uid, name: d.title} } AS documents
"""

_GAPS_Q = """
MATCH (a:ThreatActor)-[:USES]->(t:Technique)
WHERE a.uid IN $actors
  AND NOT EXISTS {
    MATCH (d:DetectionStrategy)-[:DETECTS]->(t)
    MATCH (d)-[:HAS_ANALYTIC]->(an:Analytic)
    WHERE $platform IS NULL
       OR any(x IN coalesce(an.platforms, []) WHERE toLower(x) = toLower($platform))
  }
RETURN t.uid AS technique, t.name AS name, collect(DISTINCT a.uid) AS actors
ORDER BY technique
"""

_MITIGATIONS_Q = """
MATCH (m:Mitigation)-[:MITIGATES]->(t:Technique) WHERE t.uid IN $techniques
RETURN m.uid AS mitigation, m.name AS name, collect(DISTINCT t.uid) AS covers
"""


def exposure(
    db: GraphDB,
    *,
    actor_uids: list[str] | None = None,
    sector: str | None = None,
    min_epss: float | None = None,
    limit: int = 25,
) -> list[dict]:
    """KEV vulnerabilities on inventory assets: one row per (asset, product, CVE), ordered
    ``ransomware DESC, epss DESC`` (missing EPSS last), then cve and asset.

    ``actors`` lists the ThreatActors exploiting the CVE. ``actor_uids`` (empty means no
    filter) and ``sector`` (a ``sector:<slug>`` uid or a bare slug) keep only rows with an
    exploiting actor that is in ``actor_uids`` and targets ``sector``, and ``actors`` then
    lists only those. ``techniques`` are the CVE's ``ENABLES`` techniques and
    ``mitigations`` every Mitigation of those techniques."""
    if sector is not None and not sector.startswith("sector:"):
        sector = f"sector:{sector}"
    rows = db.run_read(
        _EXPOSURE_Q,
        actors=list(actor_uids) if actor_uids else None,
        sector=sector,
        min_epss=None if min_epss is None else float(min_epss),
        limit=clamp_int(limit, 0, _MAX_ROWS),
    )
    for r in rows:
        for k in ("actors", "techniques", "mitigations"):
            r[k] = sorted(r[k])
    return rows


def actor_profile(db: GraphDB, actor_uid: str) -> dict:
    """Everything the graph holds on one ThreatActor; ``{}`` if ``actor_uid`` is not one.

    ``actor`` is ``{uid, name}`` and ``aliases`` a list of strings. The other values are
    uid-sorted ``{uid, name}`` lists; ``countries`` items also carry ``relation``
    (``ORIGINATES_FROM`` or ``TARGETS``) and ``documents`` covers both ``DESCRIBES`` and
    chunk ``MENTIONS``."""
    rows = db.run_read(_PROFILE_Q, uid=actor_uid)
    if not rows:
        return {}
    out = rows[0]
    for k in (
        "countries",
        "sectors",
        "techniques",
        "software",
        "cves",
        "campaigns",
        "documents",
    ):
        out[k] = sorted(out[k], key=lambda x: (x["uid"], x.get("relation", "")))
    return out


def coverage_gaps(
    db: GraphDB, actor_uids: list[str], platform: str | None = None
) -> list[dict]:
    """Techniques used by ``actor_uids`` that no DetectionStrategy DETECTS through an
    Analytic on ``platform`` (any platform when ``None``; case-insensitive). Platforms come
    from ``Analytic.platforms`` via ``HAS_ANALYTIC``: ATT&CK v18+ strategies carry none.
    Rows ``{technique, name, actors}`` sorted by technique."""
    rows = db.run_read(_GAPS_Q, actors=list(actor_uids), platform=platform)
    for r in rows:
        r["actors"] = sorted(r["actors"])
    return rows


def mitigation_coverage(
    db: GraphDB, technique_uids: list[str], top_n: int = 10
) -> list[dict]:
    """Greedy set cover of ``technique_uids`` by Mitigations. Each step takes the
    mitigation covering the most still-uncovered techniques (ties: lower uid) and stops at
    ``top_n`` picks or when no mitigation adds coverage. Rows ``{mitigation, name, covers,
    marginal_gain}``: ``covers`` is every requested technique it mitigates (sorted),
    ``marginal_gain`` how many of them were still uncovered."""
    top_n = clamp_int(top_n, 0, _MAX_ROWS)
    wanted = list(dict.fromkeys(technique_uids))
    if not wanted or not top_n:
        return []
    cands = {
        r["mitigation"]: (r["name"], set(r["covers"]))
        for r in db.run_read(_MITIGATIONS_Q, techniques=wanted)
    }
    uncovered = set(wanted)
    out: list[dict] = []
    while cands and len(out) < top_n:
        best = min(cands, key=lambda m: (-len(cands[m][1] & uncovered), m))
        name, covers = cands.pop(best)
        gain = len(covers & uncovered)
        if gain == 0:
            break
        uncovered -= covers
        out.append(
            {
                "mitigation": best,
                "name": name,
                "covers": sorted(covers),
                "marginal_gain": gain,
            }
        )
    return out


# Template row keys whose plain string values (or string list items) are node uids.
# Values that are ``{uid, name}`` dicts (actor_profile) are recognised by shape instead.
_UID_KEYS = frozenset(
    {
        "asset", "product", "cve", "actors", "technique", "techniques",
        "mitigation", "mitigations", "covers",
    }
)  # fmt: skip


def _render(value: object, key: str, uids: list[str]) -> str:
    if isinstance(value, dict):
        uid = value.get("uid")
        if uid:
            uids.append(uid)
            text = node_text(uid, value.get("name"))
            return f"{text} {value['relation']}" if value.get("relation") else text
        return ", ".join(f"{k}={_render(v, k, uids)}" for k, v in value.items())
    if isinstance(value, list | tuple):
        return ", ".join(_render(v, key, uids) for v in value)
    if isinstance(value, str) and key in _UID_KEYS:
        uids.append(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def rows_to_facts(name: str, rows: list[dict]) -> list[Fact]:
    """One ``Fact`` per template row, in row order. Scores are normalised to (0, 1] so
    they fuse fairly with edge-fact scores: row ``i`` of ``n`` scores ``1 - i / n``.

    ``text`` is ``"<name>: key=value; ..."`` over the non-empty values, nodes rendered as
    ``Name (uid)``; ``uids`` collects every node uid in the row. ``source`` is
    ``template:<name>`` and ``authoritative`` is False: a row joins several edges and
    per-edge provenance is not carried."""
    facts: list[Fact] = []
    n = len(rows)
    for i, row in enumerate(rows):
        uids: list[str] = []
        parts = [
            f"{k}={_render(v, k, uids)}"
            for k, v in row.items()
            if v is not None and v != [] and v != {} and v != ""
        ]
        facts.append(
            Fact(
                text=f"{name}: " + "; ".join(parts),
                uids=tuple(dict.fromkeys(uids)),
                source=f"template:{name}",
                authoritative=False,
                score=1.0 - i / n,
            )
        )
    return facts
