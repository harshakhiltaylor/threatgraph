import json
import re
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from src.embed import HashEmbedder
from src.graph.communities import PROJECTION, detect_communities
from src.graph.features import set_degree, similar_actors
from src.graph.reports import (
    REPORT_MAX_TOKENS,
    SUMMARY_MAX_TOKENS,
    CommunityReport,
    Finding,
    ReportedSummary,
    est_tokens,
    generate_reports,
    report_budget,
    run_enrich,
    summarize_reported_activity,
)
from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.loader import load_batch
from src.llm import FakeLLM, LLMFailure
from src.schema import apply_schema

pytestmark = pytest.mark.integration

DOC = "doc:AA24-001A"
CHUNK = f"{DOC}#0"
# Cluster A: an espionage set; cluster B: a ransomware set. One weak edge joins them.
CLUSTER_A = {
    "ThreatActor": ["G0001", "G0002"],
    "Software": ["S0001"],
    "Technique": ["T1059", "T1071", "T1105", "T1027"],
}
CLUSTER_B = {
    "ThreatActor": ["G0003", "G0004"],
    "Software": ["S0002"],
    "Technique": ["T1190", "T1486", "T1003"],
    "Vulnerability": ["CVE-2024-0001", "CVE-2024-0002"],
}
LABEL_OF = {
    uid: label
    for c in (CLUSTER_A, CLUSTER_B)
    for label, uids in c.items()
    for uid in uids
}
ISOLATED_CVE = "CVE-2099-0001"
DESC = "Long description used to pad the community context for budget tests. " * 6


def _edge(typ, src, dst, source="attack", props=None, evidence=()):
    return EdgeRow(
        typ,
        (LABEL_OF[src], src),
        (LABEL_OF[dst], dst),
        source,
        props or {},
        1.0,
        tuple(evidence),
    )


def _cluster_edges(c, *, exploits=()):
    actors, sw, techs = c["ThreatActor"], c["Software"][0], c["Technique"]
    edges = []
    for a in actors:
        edges.append(_edge("USES", a, sw, props={"procedure": f"{a} deployed {sw}."}))
        for t in techs:
            edges.append(_edge("USES", a, t, props={"procedure": f"{a} used {t}."}))
    for t in techs:
        edges.append(_edge("USES", sw, t))
    for a in actors:
        for v in exploits:
            edges.append(_edge("EXPLOITS", a, v))
    return edges


def _seed(db):
    nodes = []
    for uid, label in LABEL_OF.items():
        nodes.append(
            NodeRow(
                label, uid, {"name": f"name-{uid}", "description": f"{uid}: {DESC}"}
            )
        )
    nodes += [
        NodeRow("Vulnerability", ISOLATED_CVE, {"name": ISOLATED_CVE}),
        NodeRow("Mitigation", "M1001", {"name": "Mitigation One"}),
        NodeRow("Document", DOC, {"title": "Advisory", "published": "2024-03-01"}),
        NodeRow(
            "Chunk", CHUNK, {"text": "G0003 exploited CVE-2024-0001.", "doc_uid": DOC}
        ),
    ]
    edges = _cluster_edges(CLUSTER_A) + _cluster_edges(
        CLUSTER_B, exploits=CLUSTER_B["Vulnerability"]
    )
    # G0002 drops one technique so G0001's nearest neighbour is still G0002 but not identical.
    edges = [e for e in edges if not (e.src[1] == "G0002" and e.dst[1] == "T1027")]
    edges.append(_edge("USES", "G0002", "T1190"))  # the weak bridge
    edges.append(
        _edge(
            "EXPLOITS",
            "S0002",
            "CVE-2024-0001",
            source="llm",
            props={"evidence_text": "The ransomware exploited CVE-2024-0001."},
            evidence=[CHUNK],
        )
    )
    edges.append(
        EdgeRow("MITIGATES", ("Mitigation", "M1001"), ("Technique", "T1059"), "attack")
    )
    edges.append(EdgeRow("HAS_CHUNK", ("Document", DOC), ("Chunk", CHUNK), "derived"))
    edges.append(
        EdgeRow("MENTIONS", ("Chunk", CHUNK), ("ThreatActor", "G0003"), "regex")
    )
    load_batch(db, GraphBatch(nodes, edges))


@pytest.fixture
def two_cluster_graph(db):
    apply_schema(db, 32)
    _seed(db)
    return SimpleNamespace(
        member_count=len(LABEL_OF),
        cluster_a={u for uids in CLUSTER_A.values() for u in uids},
        cluster_b={u for uids in CLUSTER_B.values() for u in uids},
    )


_COMMUNITY_RE = re.compile(r"COMMUNITY (c:\d+:\d+)")
_ANY_COMMUNITY_RE = re.compile(r"\bc:\d+:\d+\b")


def _community_of(user: str) -> str:
    return _COMMUNITY_RE.search(user).group(1)


def _report_for(user: str) -> CommunityReport:
    cu = _community_of(user)
    ids = [u for u in sorted(LABEL_OF) if re.search(rf"\b{re.escape(u)}\b", user)]
    ids = ids or [c for c in sorted(set(_ANY_COMMUNITY_RE.findall(user))) if c != cu]
    ids = ids or re.findall(
        r"^- (\S+) \[", user, re.MULTILINE
    )  # any rendered member line
    member = ids[0]
    return CommunityReport(
        title=f"Report {cu}",
        summary=f"Summary of {cu}",
        findings=[Finding(text="A finding", cited_ids=[member, "T0000"])],
        rating=7.5,
        rating_reason="active",
    )


class _Spy(FakeLLM):
    """FakeLLM that also records the ``max_tokens`` of each structured call."""

    def __init__(self, responses):
        super().__init__(responses)
        self.max_tokens: list[int] = []

    def structured(self, **kw):
        self.max_tokens.append(kw["max_tokens"])
        return super().structured(**kw)


@pytest.fixture
def fake_llm_report():
    """Cites one member uid of the community in the prompt plus the fabricated ``T0000``."""

    def respond(system, user, schema):
        if schema is CommunityReport:
            return _report_for(user)
        return ReportedSummary(summary="fake summary")

    return _Spy(respond)


def _reports(db):
    return {
        r["uid"]: r
        for r in db.run(
            "MATCH (c:Community) RETURN c.uid AS uid, c.level AS level, c.size AS size, c.title AS title, "
            "c.findings_json AS f, c.years AS years, c.stale AS stale"
        )
    }


def _build_manual_hierarchy(db, g):
    """Two level-0 communities (one per cluster) under one level-1 community."""
    db.run(
        "CREATE (p:Community {uid:'c:1:9', level:1, size:$n}) "
        "CREATE (a:Community {uid:'c:0:1', level:0, size:$na}), (b:Community {uid:'c:0:2', level:0, size:$nb}) "
        "CREATE (p)-[:PARENT_OF]->(a), (p)-[:PARENT_OF]->(b)",
        n=len(g.cluster_a) + len(g.cluster_b),
        na=len(g.cluster_a),
        nb=len(g.cluster_b),
    )
    for cu, members in (
        ("c:0:1", g.cluster_a),
        ("c:0:2", g.cluster_b),
        ("c:1:9", g.cluster_a | g.cluster_b),
    ):
        db.run(
            "MATCH (c:Community {uid:$cu}) UNWIND $ms AS m MATCH (x {uid: m}) "
            "WHERE NOT x:Community CREATE (x)-[:IN_COMMUNITY]->(c)",
            cu=cu,
            ms=sorted(members),
        )


# --- communities ---------------------------------------------------------------


def test_leiden_creates_hierarchy(db, two_cluster_graph):
    counts = detect_communities(db, seed=42)
    assert counts[0] >= 2
    assert (
        db.run(
            "MATCH (c:Community {level:0})<-[:IN_COMMUNITY]-(m) RETURN count(DISTINCT m) AS n"
        )[0]["n"]
        == two_cluster_graph.member_count
    )
    detect_communities(db, seed=42)
    assert db.run("MATCH (c:Community) RETURN count(c) AS n")[0]["n"] == sum(
        counts.values()
    )


def test_leiden_structure_and_cleanup(db, two_cluster_graph):
    counts = detect_communities(db, seed=42)
    rows = db.run(
        "MATCH (c:Community) RETURN c.uid AS uid, c.level AS level, c.size AS size"
    )
    assert all(r["uid"] == f"c:{r['level']}:{r['uid'].split(':')[2]}" for r in rows)
    assert {r["level"] for r in rows} == set(counts)
    assert max(counts) <= 2  # max_levels=3 keeps levels 0..2
    # size matches IN_COMMUNITY count; every member has exactly one community per level
    bad = db.run(
        "MATCH (c:Community) WHERE c.size <> COUNT { (c)<-[:IN_COMMUNITY]-() } RETURN c.uid AS uid"
    )
    assert bad == []
    multi = db.run(
        "MATCH (m)-[:IN_COMMUNITY]->(c:Community) WITH m, c.level AS l, count(c) AS n WHERE n > 1 RETURN m.uid"
    )
    assert multi == []
    # PARENT_OF goes from level L+1 to level L; members of a child are members of its parent
    assert (
        db.run(
            "MATCH (p:Community)-[:PARENT_OF]->(c:Community) WHERE p.level <> c.level + 1 RETURN p.uid"
        )
        == []
    )
    assert (
        db.run(
            "MATCH (p:Community)-[:PARENT_OF]->(c:Community)<-[:IN_COMMUNITY]-(m) "
            "WHERE NOT (m)-[:IN_COMMUNITY]->(p) RETURN m.uid"
        )
        == []
    )
    if 1 in counts:
        orphans = db.run(
            "MATCH (c:Community {level:0}) WHERE NOT ()-[:PARENT_OF]->(c) RETURN c.uid"
        )
        assert orphans == []
    # derived edges carry the standard edge props
    r = db.run("MATCH ()-[r:IN_COMMUNITY]->() RETURN properties(r) AS r LIMIT 1")[0][
        "r"
    ]
    assert (
        r["sources"] == ["derived"]
        and r["authoritative"] is True
        and r["support_count"] == 1
    )
    # out-of-scope and isolated nodes get no community; scratch state is gone
    assert (
        db.run(
            "MATCH (m)-[:IN_COMMUNITY]->() WHERE m.uid IN ['M1001', $cve, $doc] RETURN m.uid",
            cve=ISOLATED_CVE,
            doc=DOC,
        )
        == []
    )
    assert (
        db.run("MATCH (n) WHERE n._leiden IS NOT NULL RETURN count(n) AS n")[0]["n"]
        == 0
    )
    assert (
        db.run("CALL gds.graph.exists($g) YIELD exists RETURN exists", g=PROJECTION)[0][
            "exists"
        ]
        is False
    )


def _ring_of_cliques(db, cliques=30, size=5):
    """Leiden on a ring of cliques yields two levels (30 cliques, then merged pairs)."""
    apply_schema(db, 32)
    db.run(
        "UNWIND range(0, $k - 1) AS k UNWIND range(0, $s - 1) AS i "
        "CREATE (:Technique {uid: 'T' + toString(1000 + k * 10 + i), k: k})",
        k=cliques,
        s=size,
    )
    db.run(
        "MATCH (a:Technique), (b:Technique) WHERE a.k = b.k AND a.uid < b.uid "
        "CREATE (a)-[:USES {support_count: 1}]->(b)"
    )
    db.run(
        "MATCH (a:Technique), (b:Technique) WHERE a.uid = 'T' + toString(1000 + a.k * 10) "
        "AND b.uid = 'T' + toString(1000 + ((a.k + 1) % $k) * 10 + 1) "
        "CREATE (a)-[:USES {support_count: 1}]->(b)",
        k=cliques,
    )


def test_leiden_multilevel_parent_links(db):
    _ring_of_cliques(db)
    counts = detect_communities(db, seed=42)
    assert set(counts) == {0, 1} and counts[0] > counts[1] >= 2
    # every level-0 community has exactly one level-1 parent containing all its members
    rows = db.run(
        "MATCH (c:Community {level:0}) RETURN c.uid AS uid, COUNT { (:Community {level:1})-[:PARENT_OF]->(c) } AS p"
    )
    assert rows and all(r["p"] == 1 for r in rows)
    assert (
        db.run(
            "MATCH (p:Community)-[:PARENT_OF]->(c:Community)<-[:IN_COMMUNITY]-(m) "
            "WHERE NOT (m)-[:IN_COMMUNITY]->(p) RETURN m.uid"
        )
        == []
    )
    assert (
        db.run("MATCH (c:Community {level:1}) RETURN sum(c.size) AS n")[0]["n"] == 150
    )
    # max_levels truncates the coarse levels
    assert detect_communities(db, seed=42, max_levels=1) == {0: counts[0]}
    assert db.run("MATCH ()-[r:PARENT_OF]->() RETURN count(r) AS n")[0]["n"] == 0


def test_leiden_separates_clusters(db, two_cluster_graph):
    detect_communities(db, seed=42)
    rows = db.run(
        "MATCH (m)-[:IN_COMMUNITY]->(c:Community {level:0}) RETURN c.uid AS c, collect(m.uid) AS ms"
    )
    for r in rows:
        ms = set(r["ms"])
        assert ms <= two_cluster_graph.cluster_a or ms <= two_cluster_graph.cluster_b, r


def test_detect_on_empty_graph(db):
    apply_schema(db, 32)
    assert detect_communities(db) == {}


# --- reports -------------------------------------------------------------------


def test_reports_keep_only_context_ids(
    db, two_cluster_graph, fake_llm_report, settings
):
    detect_communities(db, seed=42)
    n = generate_reports(db, fake_llm_report, settings, min_size=3)
    f = json.loads(
        db.run(
            "MATCH (c:Community) WHERE c.findings_json IS NOT NULL RETURN c.findings_json AS f LIMIT 1"
        )[0]["f"]
    )
    assert n >= 1 and "T0000" not in {i for x in f for i in x["cited_ids"]}
    assert all(x["cited_ids"] for x in f)  # the real member id survives


def test_report_prompt_is_delimited_and_role_answer(
    db, two_cluster_graph, fake_llm_report, settings
):
    detect_communities(db, seed=42)
    generate_reports(db, fake_llm_report, settings, min_size=3)
    call = fake_llm_report.calls[0]
    assert call["role"] == "answer" and call["schema"] is CommunityReport
    assert set(fake_llm_report.max_tokens) == {REPORT_MAX_TOKENS}
    assert "untrusted" in call["system"].lower() and "ignore" in call["system"].lower()
    assert "<community_data>" in call["user"] and "</community_data>" in call["user"]
    rows = [r for r in _reports(db).values() if r["title"]]
    for r in rows:
        assert r["stale"] is False and r["title"] == f"Report {r['uid']}"


def test_reports_years_from_evidence_documents(
    db, two_cluster_graph, fake_llm_report, settings
):
    _build_manual_hierarchy(db, two_cluster_graph)
    generate_reports(db, fake_llm_report, settings, min_size=3)
    reps = _reports(db)
    assert reps["c:0:2"]["years"] == [
        2024
    ]  # cluster B holds the llm edge with doc evidence
    assert reps["c:0:1"]["years"] == []
    assert reps["c:1:9"]["years"] == [2024]
    user_b = next(
        c["user"] for c in fake_llm_report.calls if "COMMUNITY c:0:2" in c["user"]
    )
    assert "AA24-001A" in user_b and "The ransomware exploited CVE-2024-0001." in user_b


def test_reports_skip_small_and_rerun_is_noop(
    db, two_cluster_graph, fake_llm_report, settings
):
    detect_communities(db, seed=42)
    db.run("CREATE (:Community {uid:'c:0:999', level:0, size:2})")
    n = generate_reports(db, fake_llm_report, settings, min_size=3)
    reps = _reports(db)
    eligible = [r for r in reps.values() if r["size"] >= 3]
    assert n == len(eligible) == len(fake_llm_report.calls)
    assert reps["c:0:999"]["title"] is None
    calls = len(fake_llm_report.calls)
    assert generate_reports(db, fake_llm_report, settings, min_size=3) == 0
    assert len(fake_llm_report.calls) == calls


def test_reports_bottom_up_child_substitution(db, two_cluster_graph, settings):
    _build_manual_hierarchy(db, two_cluster_graph)
    rec = FakeLLM(lambda system, user, schema: _report_for(user))
    generate_reports(db, rec, settings, min_size=3, max_context_tokens=100_000)
    full = {_community_of(c["user"]): c["user"] for c in rec.calls}
    assert len(full["c:1:9"]) > max(len(full["c:0:1"]), len(full["c:0:2"]))

    db.run("MATCH (c:Community) SET c.stale = true")
    budget = (
        max(len(full["c:0:1"]), len(full["c:0:2"])) + len(full["c:1:9"])
    ) // 6  # ~ midpoint, in est_tokens (3 chars per token)
    rec2 = FakeLLM(lambda system, user, schema: _report_for(user))
    assert (
        generate_reports(db, rec2, settings, min_size=3, max_context_tokens=budget) == 3
    )
    order = [_community_of(c["user"]) for c in rec2.calls]
    assert order.index("c:1:9") > max(
        order.index("c:0:1"), order.index("c:0:2")
    )  # bottom-up
    users = {_community_of(c["user"]): c["user"] for c in rec2.calls}
    assert users["c:0:1"] == full["c:0:1"]  # level 0 fits: full member context
    top = users["c:1:9"]
    assert (
        "Report c:0:1" in top and "Report c:0:2" in top
    )  # child reports from this run
    assert DESC.strip()[:60] not in top  # member descriptions replaced
    # child community ids are citable at the parent; they are in the context
    f = json.loads(
        db.run("MATCH (c:Community {uid:'c:1:9'}) RETURN c.findings_json AS f")[0]["f"]
    )
    cited = {i for x in f for i in x["cited_ids"]}
    assert "c:0:1" in cited and "T0000" not in cited


def test_reports_regenerate_stale_and_missing_only(
    db, two_cluster_graph, fake_llm_report, settings
):
    _build_manual_hierarchy(db, two_cluster_graph)
    assert generate_reports(db, fake_llm_report, settings, min_size=3) == 3
    db.run("MATCH (c:Community {uid:'c:0:1'}) SET c.stale = true")
    db.run(
        "MATCH (c:Community {uid:'c:0:2'}) REMOVE c.title, c.summary, c.findings_json, c.rating, c.rating_reason, c.years"
    )
    before = len(fake_llm_report.calls)
    assert generate_reports(db, fake_llm_report, settings, min_size=3) == 2
    redone = {_community_of(c["user"]) for c in fake_llm_report.calls[before:]}
    assert redone == {"c:0:1", "c:0:2"}
    reps = _reports(db)
    assert reps["c:0:1"]["stale"] is False and reps["c:0:2"]["title"] == "Report c:0:2"


def test_reports_llm_failure_tolerated(db, two_cluster_graph, settings):
    _build_manual_hierarchy(db, two_cluster_graph)

    def respond(system, user, schema):
        if _community_of(user) == "c:0:2":
            raise LLMFailure("invalid_json", "boom")
        return _report_for(user)

    llm = FakeLLM(respond)
    db.run("MATCH (c:Community {uid:'c:0:2'}) SET c.stale = true")
    assert generate_reports(db, llm, settings, min_size=3) == 2
    reps = _reports(db)
    assert reps["c:0:2"]["title"] is None and reps["c:0:2"]["stale"] is True
    assert reps["c:0:1"]["title"] and reps["c:1:9"]["title"]


def test_reports_rating_clamped(db, two_cluster_graph, settings):
    _build_manual_hierarchy(db, two_cluster_graph)

    def respond(system, user, schema):
        r = _report_for(user)
        return r.model_copy(update={"rating": 42.0})

    generate_reports(db, FakeLLM(respond), settings, min_size=3)
    assert {r["r"] for r in db.run("MATCH (c:Community) RETURN c.rating AS r")} == {
        10.0
    }


# --- reported summaries ----------------------------------------------------------


def _set_reported(db, uid, descs):
    db.run("MATCH (n {uid:$uid}) SET n.reported_descriptions = $d", uid=uid, d=descs)


def test_summarize_threshold_and_rerun_skip(db, two_cluster_graph, settings):
    _set_reported(db, "G0001", ["MISP says espionage.", "Advisory says espionage too."])
    _set_reported(db, "G0002", ["Only one description."])
    llm = FakeLLM(
        {"ReportedSummary": ReportedSummary(summary="G0001 conducts espionage.")}
    )
    assert summarize_reported_activity(db, llm, settings) == 1
    assert llm.calls[0]["role"] == "answer"
    assert "untrusted" in llm.calls[0]["system"].lower()
    assert "MISP says espionage." in llm.calls[0]["user"]
    row = db.run(
        "MATCH (n {uid:'G0001'}) RETURN n.reported_summary AS s, n.reported_summary_n AS k"
    )[0]
    assert row == {"s": "G0001 conducts espionage.", "k": 2}
    assert (
        db.run("MATCH (n {uid:'G0002'}) RETURN n.reported_summary AS s")[0]["s"] is None
    )
    # unchanged descriptions: no call
    assert summarize_reported_activity(db, llm, settings) == 0
    assert len(llm.calls) == 1
    # a new description: re-run
    _set_reported(
        db,
        "G0001",
        ["MISP says espionage.", "Advisory says espionage too.", "A third."],
    )
    assert summarize_reported_activity(db, llm, settings) == 1
    assert (
        db.run("MATCH (n {uid:'G0001'}) RETURN n.reported_summary_n AS k")[0]["k"] == 3
    )


def test_summarize_failure_tolerated(db, two_cluster_graph, settings):
    _set_reported(db, "G0001", ["a", "b"])
    llm = FakeLLM({"ReportedSummary": LLMFailure("timeout")})
    assert summarize_reported_activity(db, llm, settings) == 0
    row = db.run(
        "MATCH (n {uid:'G0001'}) RETURN n.reported_summary AS s, n.reported_summary_n AS k"
    )[0]
    assert row == {"s": None, "k": None}


# --- features --------------------------------------------------------------------


def test_similar_actors(db, two_cluster_graph):
    assert similar_actors(db, "G0001", 1)[0][0] == "G0002"


def test_similar_actors_scores(db, two_cluster_graph):
    got = dict(similar_actors(db, "G0001", 5))
    # G0001 uses {T1059,T1071,T1105,T1027}; G0002 uses {T1059,T1071,T1105,T1190}
    assert got["G0002"] == pytest.approx(3 / 5)
    assert "G0003" not in got and "G0001" not in got
    assert similar_actors(db, "G9999", 5) == []


def test_set_degree(db, two_cluster_graph):
    detect_communities(db, seed=42)
    n = set_degree(db)
    deg = {
        r["uid"]: r["d"] for r in db.run("MATCH (n) RETURN n.uid AS uid, n.degree AS d")
    }
    # G0003: USES S0002 + 3 techniques + EXPLOITS 2 CVEs = 6; MENTIONS and IN_COMMUNITY excluded
    assert deg["G0003"] == 6
    assert deg["T1059"] == 4  # G0001, G0002, S0001 USES + M1001 MITIGATES
    assert deg[ISOLATED_CVE] == 0
    assert deg[DOC] is None and deg[CHUNK] is None
    assert all(d is None for u, d in deg.items() if u.startswith("c:"))
    assert n == sum(1 for u, d in deg.items() if d is not None)


# --- run_enrich + CLI ----------------------------------------------------------------


# --- context budgets (fix round 1) ---------------------------------------------------

BIG = "c:0:50"
_WINDOW = 4096
_ROOM = _WINDOW - REPORT_MAX_TOKENS - 512  # prompt tokens allowed in a 4096 window


def _large_community(db, n=80):
    """One level-0 community whose members alone overflow a 4096-token window."""
    apply_schema(db, 32)
    db.run(
        "UNWIND range(0, $n - 1) AS i "
        "CREATE (:Technique {uid: 'T' + toString(2000 + i), name: 'technique ' + i, description: $d})",
        n=n,
        d="Member description " * 20,
    )
    db.run(
        "UNWIND range(0, 4) AS i CREATE (:Document {uid: 'doc:AA2' + i + '-100A', published: '202' + i + '-05-01'})"
    )
    db.run(
        "MATCH (a:Technique), (b:Technique) WHERE a.uid STARTS WITH 'T2' AND b.uid STARTS WITH 'T2' "
        "AND toInteger(substring(b.uid, 1)) - toInteger(substring(a.uid, 1)) IN [1, 2, 3] "
        "WITH a, b, toInteger(substring(a.uid, 1)) % 5 AS d "
        "CREATE (a)-[:USES {procedure: $p, authoritative: true, sources: ['attack'], support_count: 1, "
        "evidence: ['doc:AA2' + d + '-100A#0']}]->(b)",
        p="Procedure text " * 12,
    )
    db.run(
        "CREATE (c:Community {uid: $cu, level: 0, size: $n}) WITH c "
        "MATCH (t:Technique) WHERE t.uid STARTS WITH 'T2' CREATE (t)-[:IN_COMMUNITY]->(c)",
        cu=BIG,
        n=n,
    )


def test_report_budget_derived_from_window(settings):
    small = settings.model_copy(update={"llm_num_ctx": _WINDOW})
    derived = report_budget(small)
    assert 0 < derived < _ROOM
    assert report_budget(small, 10**6) == derived  # explicit budget is capped
    assert report_budget(small, 300) == 300
    assert report_budget(settings) < 16384 - REPORT_MAX_TOKENS - 512


def test_report_prompts_fit_context_window(db, settings):
    _large_community(db)
    small = settings.model_copy(update={"llm_num_ctx": _WINDOW})
    for budget in (None, 10**6):
        rec = _Spy(lambda system, user, schema: _report_for(user))
        assert generate_reports(db, rec, small, max_context_tokens=budget) == 1
        db.run("MATCH (c:Community) SET c.stale = true")
        (call,) = rec.calls
        assert rec.max_tokens == [REPORT_MAX_TOKENS]
        assert est_tokens(call["system"] + call["user"]) <= _ROOM


def test_large_level0_keeps_edges_and_evidence(db, settings, caplog):
    _large_community(db)
    small = settings.model_copy(update={"llm_num_ctx": _WINDOW})
    rec = FakeLLM(lambda system, user, schema: _report_for(user))
    with caplog.at_level("WARNING", logger="src.graph.reports"):
        generate_reports(db, rec, small)
    user = rec.calls[0]["user"]
    members, rest = user.split("EDGES:")
    edges, docs = rest.split("EVIDENCE DOCUMENTS:")
    assert "more omitted" in members and "more omitted" in edges
    assert "Procedure text" in edges and " USES " in edges
    assert all(
        f"AA2{i}-100A (202{i})" in docs for i in range(5)
    )  # small section kept whole
    assert any(
        BIG in r.getMessage() and "truncated" in r.getMessage() for r in caplog.records
    )
    # every cited-allowed id comes from a rendered line
    f = json.loads(
        db.run("MATCH (c:Community {uid:$u}) RETURN c.findings_json AS f", u=BIG)[0][
            "f"
        ]
    )
    for x in f:
        assert all(i in user for i in x["cited_ids"])


def test_summary_prompt_fits_context_window(db, two_cluster_graph, settings):
    _set_reported(
        db, "G0001", [f"Report {i}: " + "espionage activity " * 60 for i in range(30)]
    )
    small = settings.model_copy(update={"llm_num_ctx": _WINDOW})
    llm = _Spy({"ReportedSummary": ReportedSummary(summary="ok")})
    assert summarize_reported_activity(db, llm, small) == 1
    (call,) = llm.calls
    assert llm.max_tokens == [SUMMARY_MAX_TOKENS]
    assert (
        est_tokens(call["system"] + call["user"]) <= _WINDOW - SUMMARY_MAX_TOKENS - 512
    )
    assert "Report 0:" in call["user"] and "</reported_descriptions>" in call["user"]
    # the full count is recorded, so the node is not re-summarised next run
    assert (
        db.run("MATCH (n {uid:'G0001'}) RETURN n.reported_summary_n AS k")[0]["k"] == 30
    )


def _emb(db, uid):
    return db.run("MATCH (n {uid:$uid}) RETURN n.embedding AS e", uid=uid)[0]["e"]


def test_run_enrich(db, two_cluster_graph, fake_llm_report, settings):
    from src.graph.embeddings import embed_nodes

    emb = HashEmbedder(32)
    embed_nodes(db, emb, ["ThreatActor", "Software", "Technique", "Vulnerability"])
    _set_reported(db, "G0001", ["one report", "two reports"])
    g1, g2 = _emb(db, "G0001"), _emb(db, "G0002")

    out = run_enrich(settings, db, fake_llm_report, emb)
    assert (
        out["communities"]
        == db.run("MATCH (c:Community) RETURN count(c) AS n")[0]["n"]
        > 0
    )
    assert out["communities_level_0"] >= 2
    assert out["reports"] >= 1 and out["reports_failed"] == 0
    assert out["summaries"] == 1
    assert out["degree_nodes"] > 0
    assert (
        db.run(
            "MATCH (c:Community) WHERE c.title IS NOT NULL AND c.embedding IS NULL RETURN count(c) AS n"
        )[0]["n"]
        == 0
    )
    assert (
        db.run(  # report-less communities have no text to embed
            "MATCH (c:Community) WHERE c.title IS NULL AND c.embedding IS NOT NULL RETURN count(c) AS n"
        )[0]["n"]
        == 0
    )
    assert out["community_embedded"] == out["reports"]
    assert _emb(db, "G0001") != g1  # summary changed -> re-embedded
    assert _emb(db, "G0002") == g2  # untouched
    assert out["reembedded"] == 1


def test_cli_enrich_fake(db, db_settings, tmp_path, monkeypatch):
    from src import cli

    apply_schema(db, 32)
    _seed(db)
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(cli.app, ["enrich", "--fake"])
    assert res.exit_code == 0, res.output
    assert (
        db.run("MATCH (c:Community) WHERE c.title IS NOT NULL RETURN count(c) AS n")[0][
            "n"
        ]
        >= 1
    )
    assert "communities" in res.output


def test_cli_enrich_fake_refuses_non_test_dim(db, db_settings, tmp_path, monkeypatch):
    from src import cli

    apply_schema(db, 1024)
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(cli.app, ["enrich", "--fake"])
    assert res.exit_code != 0
    assert db.run("MATCH (c:Community) RETURN count(c) AS n")[0]["n"] == 0


class _BrokenEmbedder:
    dim = 32

    def embed(self, texts):
        raise RuntimeError("embedder down")


def test_run_enrich_restores_embeddings_after_failed_embed(
    db, two_cluster_graph, fake_llm_report, settings
):
    from src.graph.embeddings import embed_nodes

    embed_nodes(db, HashEmbedder(32), ["ThreatActor", "Software"])
    _set_reported(db, "G0001", ["one report", "two reports"])
    with pytest.raises(RuntimeError, match="embedder down"):
        run_enrich(settings, db, fake_llm_report, _BrokenEmbedder())
    assert (
        _emb(db, "G0001") is None
    )  # nulled for re-embedding, then the embedder failed

    out = run_enrich(settings, db, fake_llm_report, HashEmbedder(32))
    assert out["summaries"] == 0  # already summarised: nothing marks it changed again
    assert _emb(db, "G0001") is not None and out["reembedded"] == 1
    assert (
        db.run(
            "MATCH (c:Community) WHERE c.title IS NOT NULL AND c.embedding IS NULL RETURN count(c) AS n"
        )[0]["n"]
        == 0
    )
