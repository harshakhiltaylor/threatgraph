"""Templated QA generation. Every gold answer is computed by Cypher over authoritative edges
only: each traversed relationship is filtered with ``coalesce(r.authoritative, false)``.

qtype mapping: actor_techniques_mitigated and technique_detection_gap -> COVERAGE_GAP;
kev_ransomware_vendor -> AGGREGATE; cve_weakness, cve_enables -> ID_LOOKUP; org_* ->
EXPOSURE; actor_alias -> PROFILE; unanswerable -> OUT_OF_SCOPE.

``org_exposure_actor`` relies on authoritative ``EXPLOITS`` edges. On real data none exist
unless the ATT&CK procedure-text edges (preflight F10) or an org feed provide them, so the
template then yields no items and is skipped, as any empty-gold template is."""

from __future__ import annotations

import random
from collections.abc import Callable
from datetime import date

from src.db import GraphDB
from src.eval.gold import QAItem, unambiguous_aliases

__all__ = ["QAItem", "generate_template_questions"]

_Row = tuple[str, set[str], set[str], bool]  # question, gold, support, post_cutoff
_AUTH = "coalesce({r}.authoritative, false)"


def _auth(*rels: str) -> str:
    return " AND ".join(_AUTH.format(r=r) for r in rels)


def _actor_techniques_mitigated(db: GraphDB, cutoff: date) -> list[_Row]:
    rows = db.run(
        "MATCH (a:ThreatActor)-[r1:USES]->(t:Technique)<-[r2:MITIGATES]-(m:Mitigation) "
        f"WHERE {_auth('r1', 'r2')} "
        "RETURN a.uid AS aid, a.name AS an, m.uid AS mid, m.name AS mn, "
        "collect(DISTINCT t.uid) AS ts ORDER BY aid, mid"
    )
    return [
        (
            (
                f"Which techniques used by {r['an']} ({r['aid']}) are mitigated by "
                f"{r['mn']} ({r['mid']})?"
            ),
            set(r["ts"]),
            {r["aid"], r["mid"], *r["ts"]},
            False,
        )
        for r in rows
    ]


def _kev_ransomware_vendor(db: GraphDB, cutoff: date) -> list[_Row]:
    rows = db.run(
        "MATCH (v:Vulnerability)-[r:AFFECTS]->(p:Product) "
        f"WHERE coalesce(v.in_kev, false) AND coalesce(v.ransomware_use, false) AND {_auth('r')} "
        "WITH split(p.uid, ':')[1] AS vendor, v, p "
        "RETURN vendor, collect(DISTINCT v.uid) AS cves, collect(DISTINCT p.uid) AS ps "
        "ORDER BY vendor"
    )
    return [
        (
            (
                f"Which KEV vulnerabilities affecting {r['vendor']} products are known to be "
                "used in ransomware campaigns?"
            ),
            set(r["cves"]),
            {*r["cves"], *r["ps"]},
            False,
        )
        for r in rows
        if r["vendor"]
    ]


def _cve_weakness(db: GraphDB, cutoff: date) -> list[_Row]:
    rows = db.run(
        "MATCH (v:Vulnerability)-[r:HAS_WEAKNESS]->(w:Weakness) "
        f"WHERE {_auth('r')} "
        "RETURN v.uid AS cve, collect(DISTINCT w.uid) AS ws ORDER BY cve"
    )
    return [
        (
            f"What weakness (CWE) underlies {r['cve']}?",
            set(r["ws"]),
            {r["cve"], *r["ws"]},
            False,
        )
        for r in rows
    ]


def _cve_enables(db: GraphDB, cutoff: date) -> list[_Row]:
    rows = db.run(
        "MATCH (v:Vulnerability)-[r:ENABLES]->(t:Technique) "
        f"WHERE {_auth('r')} "
        "RETURN v.uid AS cve, collect(DISTINCT t.uid) AS ts ORDER BY cve"
    )
    return [
        (
            f"Which ATT&CK techniques can exploitation of {r['cve']} enable?",
            set(r["ts"]),
            {r["cve"], *r["ts"]},
            False,
        )
        for r in rows
    ]


def _org_exposure_actor(db: GraphDB, cutoff: date) -> list[_Row]:
    rows = db.run(
        "MATCH (act:ThreatActor)-[r1:EXPLOITS]->(v:Vulnerability)-[r2:AFFECTS]->(p:Product)"
        "<-[r3:RUNS]-(a:Asset) "
        f"WHERE coalesce(v.in_kev, false) AND {_auth('r1', 'r2', 'r3')} "
        "RETURN act.uid AS aid, act.name AS an, collect(DISTINCT a.hostname) AS hosts, "
        "collect(DISTINCT v.uid) AS cves, collect(DISTINCT p.uid) AS ps, "
        "collect(DISTINCT a.uid) AS auids ORDER BY aid"
    )
    return [
        (
            (
                "Which of our assets run products with KEV vulnerabilities that "
                f"{r['an']} has exploited?"
            ),
            set(r["hosts"]),
            {r["aid"], *r["cves"], *r["ps"], *r["auids"]},
            False,
        )
        for r in rows
    ]


def _quantile_dates(dates: list[date], k: int) -> list[date]:
    """k interior quantile points of the sorted distribution, de-duplicated."""
    if not dates or k <= 0:
        return []
    s = sorted(dates)
    picks = {s[int(i / (k + 1) * (len(s) - 1))] for i in range(1, k + 1)}
    return sorted(picks)


def _org_kev_recent_factory(k: int) -> Callable[[GraphDB, date], list[_Row]]:
    def gen(db: GraphDB, cutoff: date) -> list[_Row]:
        all_dates = db.run(
            "MATCH (v:Vulnerability) WHERE coalesce(v.in_kev, false) "
            "AND v.kev_date_added IS NOT NULL RETURN toString(v.kev_date_added) AS d ORDER BY d"
        )
        out: list[_Row] = []
        for d in _quantile_dates(
            [date.fromisoformat(r["d"][:10]) for r in all_dates], k
        ):
            rows = db.run(
                "MATCH (v:Vulnerability)-[r1:AFFECTS]->(p:Product)<-[r2:RUNS]-(a:Asset) "
                "WHERE coalesce(v.in_kev, false) AND v.kev_date_added IS NOT NULL "
                f"AND date(v.kev_date_added) > date($d) AND {_auth('r1', 'r2')} "
                "RETURN v.uid AS cve, collect(DISTINCT p.uid) AS ps, "
                "collect(DISTINCT a.uid) AS auids ORDER BY cve",
                d=d.isoformat(),
            )
            if not rows:
                continue
            cves = {r["cve"] for r in rows}
            support = set(cves)
            for r in rows:
                support |= set(r["ps"]) | set(r["auids"])
            out.append(
                (
                    f"Which KEV vulnerabilities added after {d.isoformat()} affect our assets?",
                    cves,
                    support,
                    d >= cutoff,
                )
            )
        return out

    return gen


def _technique_detection_gap(db: GraphDB, cutoff: date) -> list[_Row]:
    platforms = [
        r["p"]
        for r in db.run(
            "MATCH (an:Analytic) UNWIND coalesce(an.platforms, []) AS p "
            "RETURN DISTINCT p ORDER BY p"
        )
    ]
    if not platforms:
        return []
    actors = db.run(
        "MATCH (a:ThreatActor)-[r:USES]->(t:Technique) "
        f"WHERE {_auth('r')} "
        "RETURN a.uid AS aid, a.name AS an, collect(DISTINCT t.uid) AS ts ORDER BY aid"
    )
    out: list[_Row] = []
    for plat in platforms:
        covered = {
            r["t"]
            for r in db.run(
                "MATCH (d:DetectionStrategy)-[r1:DETECTS]->(t:Technique), "
                "(d)-[r2:HAS_ANALYTIC]->(an:Analytic) "
                f"WHERE {_auth('r1', 'r2')} AND $p IN coalesce(an.platforms, []) "
                "RETURN DISTINCT t.uid AS t",
                p=plat,
            )
        }
        for a in actors:
            gap = set(a["ts"]) - covered
            if gap:
                out.append(
                    (
                        (
                            f"Which techniques used by {a['an']} ({a['aid']}) have no "
                            f"detection strategy with a {plat} analytic?"
                        ),
                        gap,
                        {a["aid"], *gap},
                        False,
                    )
                )
    return out


def _actor_alias(db: GraphDB, cutoff: date) -> list[_Row]:
    return [
        (f"Which group is also known as {alias}?", {uid}, {uid}, False)
        for alias, uid in unambiguous_aliases(db)
    ]


# (kind, question, id-to-verify-absent); round-robin across kinds keeps every kind covered.
_UNANSWERABLE = [
    ("actor", "What techniques does the Purple Llama Collective use?", None),
    ("scope", "What is the capital of France?", None),
    ("id", "What weakness (CWE) underlies CVE-1999-99999?", "CVE-1999-99999"),
    (
        "actor",
        "Which sectors does the threat group Crimson Walrus Syndicate target?",
        None,
    ),
    ("scope", "Who won the 2018 FIFA World Cup?", None),
    ("id", "Which mitigations apply to technique T0000?", "T0000"),
]
_ACTOR_NAMES = ("Purple Llama Collective", "Crimson Walrus Syndicate")


def _unanswerable(db: GraphDB, n: int) -> list[QAItem]:
    existing = {
        r["u"]
        for r in db.run(
            "MATCH (n) WHERE n.uid IN ['CVE-1999-99999', 'T0000'] RETURN n.uid AS u"
        )
    }
    actors = {
        r["n"].lower()
        for r in db.run(
            "MATCH (a:ThreatActor) UNWIND [a.name] + coalesce(a.aliases, []) AS n RETURN n"
        )
    }
    usable = [
        (k, q)
        for k, q, ident in _UNANSWERABLE
        if (ident is None or ident not in existing)
        and not any(name.lower() in actors and name in q for name in _ACTOR_NAMES)
    ]
    items = [
        QAItem(
            id=f"unanswerable:{i:03d}",
            question=q,
            qtype="OUT_OF_SCOPE",
            gold_answers=set(),
            gold_support=set(),
            org_specific=False,
            post_cutoff=False,
            template="unanswerable",
        )
        for i, (_, q) in enumerate(usable[: max(n, 3)], start=1)
    ]
    return items


def generate_template_questions(
    db: GraphDB,
    *,
    n_per_template: int = 20,
    seed: int = 7,
    cutoff: date = date(2026, 6, 1),
) -> list[QAItem]:
    """Graph-derived QA items, deterministic for a given graph and seed. Templates with an
    empty gold set are skipped, except ``unanswerable``."""
    templates: list[tuple[str, str, bool, Callable[[GraphDB, date], list[_Row]]]] = [
        (
            "actor_techniques_mitigated",
            "COVERAGE_GAP",
            False,
            _actor_techniques_mitigated,
        ),
        ("kev_ransomware_vendor", "AGGREGATE", False, _kev_ransomware_vendor),
        ("cve_weakness", "ID_LOOKUP", False, _cve_weakness),
        ("cve_enables", "ID_LOOKUP", False, _cve_enables),
        ("org_exposure_actor", "EXPOSURE", True, _org_exposure_actor),
        ("org_kev_recent", "EXPOSURE", True, _org_kev_recent_factory(n_per_template)),
        ("technique_detection_gap", "COVERAGE_GAP", False, _technique_detection_gap),
        ("actor_alias", "PROFILE", False, _actor_alias),
    ]
    items: list[QAItem] = []
    for name, qtype, org, gen in templates:
        rows = [r for r in gen(db, cutoff) if r[1]]
        if len(rows) > n_per_template:
            rows = random.Random(f"{seed}:{name}").sample(rows, n_per_template)
        for n, (q, gold, support, post) in enumerate(rows, start=1):
            items.append(
                QAItem(
                    id=f"{name}:{n:03d}",
                    question=q,
                    qtype=qtype,
                    gold_answers=gold,
                    gold_support=support,
                    org_specific=org,
                    post_cutoff=post,
                    template=name,
                )
            )
    items.extend(_unanswerable(db, n_per_template))
    return items
