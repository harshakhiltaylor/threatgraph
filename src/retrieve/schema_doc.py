"""Static schema description and few-shot examples for Text2Cypher prompts."""

from __future__ import annotations

from typing import NamedTuple

SCHEMA_DOC = """Graph schema (Neo4j, read-only).

Node labels and key properties. Every entity has `uid` (its id) and usually `name`:
- ThreatActor (uid like G0001, name, aliases)
- Software (uid like S0154, name, kind: 'tool' or 'malware')
- Campaign (uid like C0024, name)
- Technique (uid like T1190 or T1059.001, name, is_subtechnique)
- Tactic (uid like TA0001, name, shortname)
- Mitigation (uid like M1050, name)
- DetectionStrategy (uid like DET0001, name), Analytic (uid), DataComponent (uid, name)
- Vulnerability (uid like CVE-2024-3400, name, in_kev, ransomware_use, epss, epss_percentile,
  kev_date_added). `epss` is a 0..1 exploit probability, `ransomware_use` is a boolean.
- Weakness (uid like CWE-77, name), AttackPattern (uid like CAPEC-1, name)
- Product (uid like cpe:vendor:product, name), Vendor (uid, name)
- Sector (uid like sector:government), Country (uid like country:RU)
- Asset (uid like asset:fw-01, hostname, criticality). Asset is SYNTHETIC inventory data, not
  real intelligence.
- Document, Chunk, Community: retrieval infrastructure. Do not query them for facts.

Relationships (direction matters):
(Technique)-[:SUBTECHNIQUE_OF]->(Technique)
(Technique)-[:IN_TACTIC]->(Tactic)
(ThreatActor|Software|Campaign)-[:USES]->(Technique|Software)
(Campaign)-[:ATTRIBUTED_TO]->(ThreatActor)
(Mitigation)-[:MITIGATES]->(Technique)
(DetectionStrategy)-[:DETECTS]->(Technique)
(DetectionStrategy)-[:HAS_ANALYTIC]->(Analytic)
(Analytic)-[:USES_DATA]->(DataComponent)
(ThreatActor)-[:EXPLOITS]->(Vulnerability)
(Vulnerability)-[:AFFECTS]->(Product)
(Product)-[:MADE_BY]->(Vendor)
(Vulnerability)-[:HAS_WEAKNESS]->(Weakness)
(Weakness)-[:CHILD_OF]->(Weakness)
(Weakness)-[:EXPLOITED_BY_PATTERN]->(AttackPattern)
(AttackPattern)-[:MAPS_TO]->(Technique)
(Vulnerability)-[:ENABLES]->(Technique)
(ThreatActor)-[:TARGETS]->(Sector|Country)
(ThreatActor)-[:ORIGINATES_FROM]->(Country)
(Asset)-[:RUNS]->(Product)

Most relationships carry: sources (list), authoritative (bool), confidence (0..1) and
support_count (int, number of supporting sources; higher means better supported).
"""


class FewShot(NamedTuple):
    question: str
    cypher: str | None
    reason: str = ""


FEW_SHOTS: tuple[FewShot, ...] = (
    FewShot(
        "How many techniques does APT29 use?",
        "MATCH (:ThreatActor {name: 'APT29'})-[:USES]->(t:Technique)\n"
        "RETURN count(DISTINCT t) AS techniques",
    ),
    FewShot(
        "Which actor-technique links have the strongest evidence?",
        "MATCH (a:ThreatActor)-[u:USES]->(t:Technique)\n"
        "RETURN a.name AS actor, t.name AS technique, u.support_count AS support\n"
        "ORDER BY support DESC, actor, technique\nLIMIT 10",
    ),
    FewShot(
        "Which of our assets are exposed to CVE-2024-3400?",
        "MATCH (a:Asset)-[:RUNS]->(p:Product)<-[:AFFECTS]-(v:Vulnerability {uid: 'CVE-2024-3400'})\n"
        "RETURN a.uid AS asset, a.hostname AS hostname, p.name AS product",
    ),
    FewShot(
        "Which techniques does FIN7 use?",
        "MATCH (a:ThreatActor {name: 'FIN7'})-[:USES]->(t:Technique)\n"
        "RETURN t.uid AS uid, t.name AS name ORDER BY uid",
    ),
    FewShot(
        "Which ransomware-linked vulnerabilities have the highest EPSS?",
        "MATCH (v:Vulnerability) WHERE v.ransomware_use = true\n"
        "RETURN v.uid AS uid, v.name AS name, v.epss AS epss ORDER BY epss DESC LIMIT 10",
    ),
    FewShot(
        "Which mitigations cover the most techniques?",
        "MATCH (m:Mitigation)-[:MITIGATES]->(t:Technique)\n"
        "RETURN m.uid AS uid, m.name AS name, count(DISTINCT t) AS techniques\n"
        "ORDER BY techniques DESC, uid LIMIT 10",
    ),
    FewShot(
        "Which threat actors target the financial sector?",
        "MATCH (a:ThreatActor)-[:TARGETS]->(s:Sector)\n"
        "WHERE toLower(s.uid) CONTAINS 'financial'\n"
        "RETURN DISTINCT a.uid AS uid, a.name AS name ORDER BY uid",
    ),
    FewShot(
        "What is the favourite food of APT29?",
        None,
        "The schema holds no such information.",
    ),
)


def render_few_shots() -> str:
    parts = []
    for fs in FEW_SHOTS:
        if fs.cypher is None:
            parts.append(
                f'Question: {fs.question}\nAnswer: {{"cypher": null, "reason": "{fs.reason}"}}'
            )
        else:
            parts.append(f"Question: {fs.question}\nCypher:\n{fs.cypher}")
    return "\n\n".join(parts)
