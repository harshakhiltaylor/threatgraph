import math

import pytest

from src.retrieve.facts import Fact, GraphContext
from src.retrieve.local import local_context
from src.retrieve.paths import connection_paths
from src.retrieve.ppr import PROJECTION, drop_projection, personalized_pagerank
from src.retrieve.templates import (
    actor_profile,
    coverage_gaps,
    exposure,
    mitigation_coverage,
    rows_to_facts,
)

pytestmark = pytest.mark.integration


def _exists(db) -> bool:
    return db.run("CALL gds.graph.exists($g) YIELD exists RETURN exists", g=PROJECTION)[0][
        "exists"
    ]


# --- brief tests -------------------------------------------------------------------------


def test_exposure_template(db, small_graph):
    rows = exposure(db)
    assert rows[0]["cve"] == "CVE-2024-3400" and rows[0]["ransomware"] is True


def test_exposure_actor_filter(db, small_graph):
    assert {r["cve"] for r in exposure(db, actor_uids=["G0001"])} == {"CVE-2024-3400"}


def test_coverage_gaps(db, small_graph):
    assert {r["technique"] for r in coverage_gaps(db, ["G0001"], "Windows")} == {"T1059.001"}


def test_mitigation_cover_greedy(db, small_graph):
    r = mitigation_coverage(db, ["T1190", "T1133", "T1078"])
    assert r[0]["marginal_gain"] >= r[-1]["marginal_gain"]


def test_paths(db, small_graph):
    p = connection_paths(db, "G0001", "CVE-2024-3400")
    assert p and "G0001" in p[0][0].uids


def test_no_path(db, small_graph):
    assert connection_paths(db, "G0001", "CWE-999") == []


def test_ppr(db, small_graph):
    r = personalized_pagerank(db, ["G0001"], target_labels=["Mitigation"], k=3)
    assert r and all(u.startswith("M") for u, _ in r)


def test_local_caps(db, small_graph):
    ctx = local_context(db, ["G0001"], max_neighbors=2)
    assert 0 < len(ctx.facts) <= 80 and ctx.community_uids


# --- exposure ----------------------------------------------------------------------------


def test_exposure_rows_and_order(db, small_graph):
    rows = exposure(db)
    assert [(r["cve"], r["asset"]) for r in rows] == [
        ("CVE-2024-3400", "asset:fw-01"),
        ("CVE-2024-3400", "asset:fw-02"),
        ("CVE-2023-42793", "asset:build-01"),  # epss .97, not ransomware
        ("CVE-2024-0012", "asset:fw-01"),  # epss .2
        ("CVE-2024-0012", "asset:fw-02"),
    ]
    top = rows[0]
    assert set(top) == {
        "asset", "criticality", "product", "cve", "epss", "ransomware",
        "actors", "techniques", "mitigations",
    }  # fmt: skip
    assert top["criticality"] == "critical"
    assert top["product"] == "cpe:paloaltonetworks:pan-os"
    assert top["epss"] == pytest.approx(0.94)
    assert top["actors"] == ["G0001"]
    assert top["techniques"] == ["T1059.001", "T1190"]
    assert top["mitigations"] == ["M1030", "M1038", "M1042", "M1050"]
    assert rows[3]["actors"] == [] and rows[3]["ransomware"] is False


def test_exposure_sector_filter(db, small_graph):
    rows = exposure(db, sector="sector:financial-services")
    assert [(r["cve"], r["actors"]) for r in rows] == [("CVE-2023-42793", ["G0002"])]
    assert exposure(db, sector="financial-services") == rows  # bare slug accepted
    assert exposure(db, sector="sector:healthcare") == []


def test_exposure_actor_and_sector_combine(db, small_graph):
    assert exposure(db, actor_uids=["G0001"], sector="sector:financial-services") == []
    assert {r["cve"] for r in exposure(db, actor_uids=["G0001", "G0002"])} == {
        "CVE-2024-3400",
        "CVE-2023-42793",
    }


def test_exposure_min_epss_and_limit(db, small_graph):
    assert {r["cve"] for r in exposure(db, min_epss=0.5)} == {"CVE-2024-3400", "CVE-2023-42793"}
    assert exposure(db, min_epss=0.99) == []
    assert len(exposure(db, limit=2)) == 2
    assert exposure(db, limit=0) == []


def test_exposure_empty_actor_list_is_no_filter(db, small_graph):
    assert exposure(db, actor_uids=[]) == exposure(db)


# --- actor profile -----------------------------------------------------------------------


def test_actor_profile(db, small_graph):
    p = actor_profile(db, "G0001")
    assert set(p) == {
        "actor", "aliases", "countries", "sectors", "techniques", "software",
        "cves", "campaigns", "documents",
    }  # fmt: skip
    assert p["actor"] == {"uid": "G0001", "name": "APT29"}
    assert "Cozy Bear" in p["aliases"]
    assert [t["uid"] for t in p["techniques"]] == [
        "T1059.001", "T1078", "T1133", "T1190", "T1566.001",
    ]  # fmt: skip
    assert [c["uid"] for c in p["cves"]] == ["CVE-2024-3400"]
    assert [s["uid"] for s in p["software"]] == ["S0154"]
    assert [c["uid"] for c in p["campaigns"]] == ["C0024"]
    assert [s["uid"] for s in p["sectors"]] == ["sector:government"]
    assert {(c["uid"], c["relation"]) for c in p["countries"]} == {
        ("country:RU", "ORIGINATES_FROM"),
        ("country:US", "TARGETS"),
    }
    assert [d["uid"] for d in p["documents"]] == ["doc:AA24-193A"]


def test_actor_profile_unknown(db, small_graph):
    assert actor_profile(db, "G9999") == {}
    assert actor_profile(db, "T1190") == {}  # not a ThreatActor


# --- coverage gaps -----------------------------------------------------------------------


def test_coverage_gaps_uses_analytic_platforms(db, small_graph):
    # DET0002 detects T1059.001, but its only analytic is Linux.
    assert coverage_gaps(db, ["G0001"], "Linux") == []
    assert coverage_gaps(db, ["G0001"], "linux") == []  # case-insensitive
    assert coverage_gaps(db, ["G0001"], "macOS") == [
        {"technique": t, "name": n, "actors": ["G0001"]}
        for t, n in [
            ("T1059.001", "PowerShell"),
            ("T1078", "Valid Accounts"),
            ("T1133", "External Remote Services"),
            ("T1190", "Exploit Public-Facing Application"),
            ("T1566.001", "Spearphishing Attachment"),
        ]
    ]


def test_coverage_gaps_no_platform_and_multi_actor(db, small_graph):
    assert coverage_gaps(db, ["G0002"]) == [
        {"technique": "T1486", "name": "Data Encrypted for Impact", "actors": ["G0002"]}
    ]
    rows = coverage_gaps(db, ["G0001", "G0002"], "Windows")
    assert rows == [
        {"technique": "T1059.001", "name": "PowerShell", "actors": ["G0001", "G0002"]},
        {"technique": "T1486", "name": "Data Encrypted for Impact", "actors": ["G0002"]},
    ]
    assert coverage_gaps(db, ["G9999"], "Windows") == []


def test_coverage_gaps_ignores_strategy_without_analytic(db, small_graph):
    db.run(
        "CREATE (d:DetectionStrategy {uid: 'DET0009'}) WITH d "
        "MATCH (t:Technique {uid: 'T1486'}) "
        "CREATE (d)-[:DETECTS {sources: ['attack'], authoritative: true, confidence: 1.0, "
        "support_count: 1}]->(t)"
    )
    assert [r["technique"] for r in coverage_gaps(db, ["G0002"])] == ["T1486"]


# --- mitigation set cover ----------------------------------------------------------------


def test_mitigation_cover_tie_break_and_stop(db, small_graph):
    r = mitigation_coverage(db, ["T1190", "T1133", "T1078"])
    # M1030 and M1032 tie at 2 -> M1030 (uid asc); then M1026 and M1032 tie at 1 -> M1026.
    assert r == [
        {
            "mitigation": "M1030",
            "name": "Network Segmentation",
            "covers": ["T1133", "T1190"],
            "marginal_gain": 2,
        },
        {
            "mitigation": "M1026",
            "name": "Privileged Account Management",
            "covers": ["T1078"],
            "marginal_gain": 1,
        },
    ]


def test_mitigation_cover_top_n_and_unknown(db, small_graph):
    assert [x["mitigation"] for x in mitigation_coverage(db, ["T1190", "T1133", "T1078"], 1)] == [
        "M1030"
    ]
    assert mitigation_coverage(db, ["T1486"]) == []  # no mitigation at all
    assert mitigation_coverage(db, []) == []


# --- rows_to_facts -----------------------------------------------------------------------


def test_rows_to_facts(db, small_graph):
    rows = exposure(db, actor_uids=["G0001"])
    facts = rows_to_facts("exposure", rows)
    assert len(facts) == len(rows)
    f = facts[0]
    assert isinstance(f, Fact) and f.source == "template:exposure"
    assert "CVE-2024-3400" in f.text and "asset:fw-01" in f.text
    assert {"asset:fw-01", "CVE-2024-3400", "G0001", "T1190", "M1030"} <= set(f.uids)
    assert facts[0].score > facts[-1].score
    prof = rows_to_facts("actor_profile", [actor_profile(db, "G0001")])
    assert "APT29 (G0001)" in prof[0].text and "T1190" in prof[0].uids
    assert rows_to_facts("exposure", []) == []


# --- local context -----------------------------------------------------------------------


def test_local_context_fact_shape(db, small_graph):
    ctx = local_context(db, ["G0001"], hops=1)
    assert isinstance(ctx, GraphContext)
    by_key = {f.uids: f for f in ctx.facts}
    f = by_key[("G0001", "T1190")]
    assert f.text == "APT29 (G0001) USES Exploit Public-Facing Application (T1190) [attack]"
    assert f.authoritative is True and f.source == "attack"
    llm = by_key[("G0001", "T1566.001")]
    assert llm.text.endswith("[attack,llm]") and llm.authoritative is True
    # every 1-hop fact touches the seed; lexical and community nodes are excluded
    assert all("G0001" in f.uids for f in ctx.facts)
    banned = {"doc:AA24-193A", "doc:AA24-193A#0", "c:0:1"}
    assert not banned & {u for f in ctx.facts for u in f.uids}
    assert ctx.community_uids == ["c:0:1"]
    assert "doc:AA24-193A#0" in ctx.chunk_uids


def test_local_context_score_formula(db, small_graph):
    ctx = local_context(db, ["G0002"], hops=1)
    f = next(x for x in ctx.facts if x.uids == ("G0002", "CVE-2023-42793"))
    assert f.authoritative is False and f.source == "llm"
    # CVE-2023-42793 entity degree: G0002, T1190, TeamCity -> 3 (MENTIONS not counted)
    assert f.score == pytest.approx(0.7 * 1 / math.log(2 + 3))
    db.run("MATCH (v {uid: 'CVE-2023-42793'}) SET v.degree = 10")
    ctx = local_context(db, ["G0002"], hops=1)
    f = next(x for x in ctx.facts if x.uids == ("G0002", "CVE-2023-42793"))
    assert f.score == pytest.approx(0.7 / math.log(12))
    assert "doc:AA24-193A#1" in ctx.chunk_uids  # edge evidence


def test_local_context_unknown_seed(db, small_graph):
    assert local_context(db, ["G9999"]) == GraphContext([], [], [])
    assert local_context(db, []) == GraphContext([], [], [])
    assert local_context(db, ["doc:AA24-193A#0"]) == GraphContext([], [], [])


def test_local_context_max_facts_one_hop_first(db, small_graph):
    full = local_context(db, ["G0001"], max_neighbors=15)
    one_hop = local_context(db, ["G0001"], hops=1)
    n1 = len(one_hop.facts)
    assert len(full.facts) > n1  # 2-hop adds facts
    assert full.facts[:n1] == one_hop.facts  # 1-hop block first, same order
    capped = local_context(db, ["G0001"], max_facts=3)
    assert capped.facts == one_hop.facts[:3]
    assert all(a.score >= b.score for a, b in zip(one_hop.facts, one_hop.facts[1:]))
    assert local_context(db, ["G0001"], max_facts=0).facts == []


def _two_hop(db, seed, **kw) -> set[tuple[str, ...]]:
    one_hop = {f.uids for f in local_context(db, [seed], hops=1).facts}
    return {f.uids for f in local_context(db, [seed], **kw).facts} - one_hop


def test_local_context_two_hop_from_top_neighbours_only(db, small_graph):
    # G0002's neighbours ranked by 1/log(2+degree): sector:financial-services (degree 1),
    # then S0154 and T1486 tie (degree 2) -> S0154 on uid. The sector adds no new edge.
    assert _two_hop(db, "G0002", max_neighbors=2) == {("G0001", "S0154")}
    wide = _two_hop(db, "G0002", max_neighbors=15)
    assert {("G0001", "S0154"), ("M1042", "T1059.001"), ("T1486", "TA0040")} <= wide
    assert _two_hop(db, "G0002", max_neighbors=0) == set()


def test_local_context_dedup(db, small_graph):
    ctx = local_context(db, ["G0001", "CVE-2024-3400"])
    keys = [f.uids for f in ctx.facts]  # no node pair in the fixture has two edge types
    assert len(keys) == len(set(keys))
    assert keys.count(("G0001", "CVE-2024-3400")) == 1
    assert len(ctx.chunk_uids) <= 8


# --- paths -------------------------------------------------------------------------------


def test_paths_facts_and_exclusions(db, small_graph):
    p = connection_paths(db, "G0001", "CWE-77")
    assert p
    path = p[0]
    assert [f.uids for f in path] == [("G0001", "CVE-2024-3400"), ("CVE-2024-3400", "CWE-77")]
    assert path[0].text == (
        "APT29 (G0001) EXPLOITS PAN-OS GlobalProtect command injection (CVE-2024-3400) [org]"
    )
    # G0002 and G0001 meet through shared entities, never through a chunk or the community
    for path in connection_paths(db, "G0002", "G0001", limit=10):
        for f in path:
            assert not {u for u in f.uids if u.startswith(("doc:", "c:"))}


def test_paths_limit_and_unknown(db, small_graph):
    many = connection_paths(db, "G0002", "G0001", limit=10)
    assert len(many) >= 2 and all(len(p) == 2 for p in many)
    assert len(connection_paths(db, "G0002", "G0001", limit=1)) == 1
    assert connection_paths(db, "G9999", "G0001") == []
    assert connection_paths(db, "G0001", "G0001") == []


def test_paths_max_hops_clamp(db, small_graph):
    # G0002 -> CWE-77 needs 3 hops (G0002-T1059.001-CVE-2024-3400-CWE-77)
    assert connection_paths(db, "G0002", "CWE-77", max_hops=2) == []
    assert connection_paths(db, "G0002", "CWE-77", max_hops=3)
    assert connection_paths(db, "G0002", "CWE-77", max_hops=0) == []  # clamped to 1
    assert connection_paths(db, "G0002", "CWE-77", max_hops=99)  # clamped to 6
    with pytest.raises(TypeError):
        connection_paths(db, "G0002", "CWE-77", max_hops="3]-(x) DETACH DELETE x //")
    with pytest.raises(TypeError):
        connection_paths(db, "G0002", "CWE-77", max_hops=2.5)


# --- PPR ---------------------------------------------------------------------------------


def test_ppr_seed_exclusion_and_targets(db, small_graph):
    r = personalized_pagerank(db, ["G0001"], target_labels=["ThreatActor", "Technique"], k=50)
    uids = [u for u, _ in r]
    assert "G0001" not in uids
    assert "G0002" in uids and "T1190" in uids
    assert all(u == "G0002" or u.startswith("T") for u in uids)
    scores = [s for _, s in r]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)
    assert len(personalized_pagerank(db, ["G0001"], target_labels=["Technique"], k=2)) == 2


def test_ppr_validation_and_unknown(db, small_graph):
    with pytest.raises(ValueError):
        personalized_pagerank(db, ["G0001"], target_labels=["Mitigation`) DETACH DELETE n //"])
    with pytest.raises(ValueError):
        personalized_pagerank(db, ["G0001"], target_labels=[])
    assert personalized_pagerank(db, ["G9999"], target_labels=["Mitigation"]) == []
    assert personalized_pagerank(db, [], target_labels=["Mitigation"]) == []


def test_ppr_projection_lifecycle(db, small_graph):
    assert not _exists(db)  # small_graph drops leftovers
    personalized_pagerank(db, ["G0001"], target_labels=["Mitigation"])
    assert _exists(db)
    personalized_pagerank(db, ["G0002"], target_labels=["Mitigation"])  # reuses it
    drop_projection(db)
    assert not _exists(db)
    drop_projection(db)  # idempotent
    assert not _exists(db)


def test_run_enrich_drops_ppr_projection(db, small_graph, settings):
    from src.embed import HashEmbedder
    from src.graph.reports import fake_enrich_llm, run_enrich

    personalized_pagerank(db, ["G0001"], target_labels=["Mitigation"])
    assert _exists(db)
    run_enrich(settings, db, fake_enrich_llm(), HashEmbedder(32))
    assert not _exists(db)
