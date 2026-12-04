import re

import pytest
from neo4j.exceptions import ClientError

from src.embed import HashEmbedder, OverlapReranker
from src.extract.resolver import Resolution
from src.llm import LLMFailure
from src.retrieve import router as router_mod
from src.retrieve.global_search import MapOutput, MapPoint
from src.retrieve.query_analysis import Mention, QType, RouterDecision
from src.retrieve.router import RetrievalResult, Retriever
from src.retrieve.text2cypher import CypherDraft

pytestmark = pytest.mark.integration

REVOKED = {"T1086": "T1059.001"}
RESOLUTIONS = {
    ("apt29", "ThreatActor"): Resolution("G0001", "ThreatActor", "alias", 1.0),
    # Resolves to a uid the graph does not hold: no path can reach it.
    ("zorg", "ThreatActor"): Resolution("ta:zorg", "ThreatActor", "alias", 1.0),
}
APT29 = Mention(name="APT29", type="ThreatActor")
DECISIONS = {
    "What is CVE-2024-3400?": RouterDecision(qtype=QType.ID_LOOKUP),
    "Profile APT29": RouterDecision(qtype=QType.PROFILE, mentions=[APT29]),
    "Are we exposed?": RouterDecision(qtype=QType.EXPOSURE),
    "How is APT29 connected to CVE-2024-3400?": RouterDecision(
        qtype=QType.CONNECTION, mentions=[APT29]
    ),
    "How is APT29 connected to Zorg?": RouterDecision(
        qtype=QType.CONNECTION,
        mentions=[APT29, Mention(name="Zorg", type="ThreatActor")],
    ),
    "What are the main themes?": RouterDecision(qtype=QType.GLOBAL),
    "What is the capital of France?": RouterDecision(qtype=QType.OUT_OF_SCOPE),
    "Which threat actors use the most techniques?": RouterDecision(
        qtype=QType.AGGREGATE
    ),
    "What should be patched first against APT29?": RouterDecision(
        qtype=QType.PRIORITIZE, mentions=[APT29]
    ),
    "Which APT29 techniques lack Windows detections?": RouterDecision(
        qtype=QType.COVERAGE_GAP, mentions=[APT29], platform="Windows"
    ),
    "What is T1086 and CVE-1999-99999?": RouterDecision(qtype=QType.PROFILE),
}
GOOD_CYPHER = (
    "MATCH (a:ThreatActor)-[:USES]->(t:Technique) "
    "RETURN a.uid AS actor, a.name AS name, count(t) AS techniques ORDER BY techniques DESC"
)
WRITE_CYPHER = "MATCH (n) DETACH DELETE n"


class StubResolver:
    def resolve(self, name, type, description=""):
        return RESOLUTIONS.get((name.lower(), type))


def _respond(cypher, points):
    def respond(system, user, schema):
        if schema is RouterDecision:
            q = re.search(r"<question>\n(.*)\n</question>", user, re.DOTALL).group(1)
            return DECISIONS[q]
        if schema is CypherDraft:
            return CypherDraft(cypher=cypher)
        if schema is MapOutput:
            return MapOutput(points=points)
        raise KeyError(schema)

    return respond


@pytest.fixture
def make_stack(db, small_graph, settings, make_fake_llm):
    def build(cypher=GOOD_CYPHER, points=(), **overrides):
        s = settings.model_copy(update=overrides)
        llm = make_fake_llm(_respond(cypher, list(points)))
        return Retriever(
            db, llm, HashEmbedder(32), OverlapReranker(), StubResolver(), s, REVOKED
        )

    return build


@pytest.fixture
def full_small_stack(make_stack):
    return make_stack()


def kinds(r: RetrievalResult) -> list[str]:
    return [i.kind for i in r.context.items]


def texts(r: RetrievalResult) -> list[str]:
    return [i.text for i in r.context.items]


# --- brief test (F2, F16 applied) --------------------------------------------------------


@pytest.mark.parametrize(
    "q,route",
    [
        ("What is CVE-2024-3400?", "ID_LOOKUP"),
        ("Profile APT29", "PROFILE"),
        ("Are we exposed?", "EXPOSURE"),
        ("How is APT29 connected to CVE-2024-3400?", "CONNECTION"),
        ("What are the main themes?", "GLOBAL"),
        ("What is the capital of France?", "OUT_OF_SCOPE"),
        ("Which threat actors use the most techniques?", "AGGREGATE"),
        ("What should be patched first against APT29?", "PRIORITIZE"),
        ("Which APT29 techniques lack Windows detections?", "COVERAGE_GAP"),
    ],
)
def test_routes(full_small_stack, q, route):  # fake router LLM keyed on question
    r = full_small_stack.retrieve(q)
    assert r.route == route and (r.context.empty == (route == "OUT_OF_SCOPE"))
    assert r.trace[0] == f"route={route}"
    assert isinstance(r.elapsed_ms, int) and r.elapsed_ms >= 0


# --- per route ---------------------------------------------------------------------------


def test_id_lookup_one_hop(full_small_stack):
    r = full_small_stack.retrieve("What is CVE-2024-3400?")
    assert "local_context seeds=1 hops=1 facts=" in "\n".join(r.trace)
    assert any("rerank top=" in t for t in r.trace)
    assert "CVE-2024-3400" in r.subgraph_uids
    assert {"T1190", "T1059.001"} <= r.technique_uids


def test_profile_contents(full_small_stack):
    r = full_small_stack.retrieve("Profile APT29")
    t = texts(r)
    assert t[0].startswith("actor_profile:")  # route-primary facts first
    assert "report" in kinds(r)
    assert any(i.key == "R:c:0:1" for i in r.context.items)
    assert "G0001" in r.subgraph_uids and "T1190" in r.technique_uids
    assert all(re.fullmatch(r"T\d{4}(\.\d{3})?", u) for u in r.technique_uids)
    assert r.technique_uids <= r.subgraph_uids


def test_local_facts_follow_primary_by_score(full_small_stack):
    r = full_small_stack.retrieve("Profile APT29")
    facts = [i for i in r.context.items if i.kind == "fact"]
    first_local = next(
        n for n, i in enumerate(facts) if not i.text.startswith("actor_profile:")
    )
    assert all(not i.text.startswith("actor_profile:") for i in facts[first_local:])


def test_exposure_templates(full_small_stack):
    r = full_small_stack.retrieve("Are we exposed?")
    t = texts(r)
    assert t[0].startswith("exposure:") and "CVE-2024-3400" in t[0]
    assert any(x.startswith("mitigation_coverage:") and "M1030" in x for x in t)
    assert {"asset:fw-01", "M1030"} <= r.subgraph_uids


def test_connection_paths(full_small_stack):
    r = full_small_stack.retrieve("How is APT29 connected to CVE-2024-3400?")
    assert any(
        re.fullmatch(r"connection_paths paths=[1-9]\d* facts=\d+", x) for x in r.trace
    )
    assert "fallback=PROFILE" not in r.trace
    assert any("EXPLOITS" in x for x in texts(r))


def test_connection_without_path_falls_back_to_profile(full_small_stack):
    r = full_small_stack.retrieve("How is APT29 connected to Zorg?")
    assert r.route == "CONNECTION" and "connection_paths paths=0 facts=0" in r.trace
    assert "fallback=PROFILE" in r.trace
    assert not r.context.empty and texts(r)[0].startswith("actor_profile:")


def test_prioritize_ppr_then_local(full_small_stack):
    r = full_small_stack.retrieve("What should be patched first against APT29?")
    t = texts(r)
    assert t[0].startswith("priority 1:")
    assert any(x.startswith("priority") and "(Mitigation)" in x for x in t)
    assert any(x.startswith("ppr seeds=1 results=") for x in r.trace)
    assert any(not x.startswith("priority") for x in t)  # local facts follow


def test_coverage_gap(full_small_stack):
    r = full_small_stack.retrieve("Which APT29 techniques lack Windows detections?")
    assert texts(r)[0].startswith("coverage_gaps:") and "T1059.001" in r.technique_uids
    assert "coverage_gaps rows=1" in r.trace


def test_aggregate_ok_uses_rows_and_chunks(make_stack):
    r = make_stack(min_rerank_score=0.0).retrieve(
        "Which threat actors use the most techniques?"
    )
    k = kinds(r)
    assert "row" in k and "chunk" in k
    assert "text2cypher status=ok rows=2" in r.trace
    rows = [i for i in r.context.items if i.kind == "row"]
    assert rows[0].key == "Q1" and "G0001" in rows[0].ids
    assert "G0001" in r.subgraph_uids


def test_aggregate_rejected_keeps_chunks(make_stack):
    r = make_stack(cypher=WRITE_CYPHER, min_rerank_score=0.0).retrieve(
        "Which threat actors use the most techniques?"
    )
    assert "text2cypher status=rejected rows=0" in r.trace
    assert "row" not in kinds(r) and "chunk" in kinds(r) and not r.context.empty


def test_global_with_points(db, make_stack):
    for i in (2, 3):
        db.run(
            "CREATE (:Community {uid: $u, level: 0, rating: 5.0, title: 't', summary: 's'})",
            u=f"c:0:{i}",
        )
    pts = [MapPoint(text="APT29 targets edge devices", score=80, cited_ids=["c:0:1"])]
    r = make_stack(points=pts).retrieve("What are the main themes?")
    assert [i.key for i in r.context.items] == ["P1"]
    assert "global_search points=1 communities=3" in r.trace
    assert "fallback=PROFILE" not in r.trace


def test_global_without_points_falls_back(full_small_stack):
    r = full_small_stack.retrieve("What are the main themes?")
    assert (
        "global_search points=0 communities=0" in r.trace
        and "fallback=PROFILE" in r.trace
    )
    assert any(x.startswith("hybrid_entities seeds=") for x in r.trace)
    assert "fact" in kinds(r)


def test_out_of_scope_skips_retrieval(full_small_stack):
    r = full_small_stack.retrieve("What is the capital of France?")
    assert (
        r.context.empty and r.context.items == [] and r.trace == ["route=OUT_OF_SCOPE"]
    )
    assert r.subgraph_uids == set() and r.technique_uids == set()


# --- notes, empty rule, failures ---------------------------------------------------------


def test_notes_revoked_and_unknown(full_small_stack):
    r = full_small_stack.retrieve("What is T1086 and CVE-1999-99999?")
    assert r.context.notes == [
        "T1086 was revoked → T1059.001",
        "unknown id CVE-1999-99999",
    ]
    assert r.analysis.remapped == {"T1086": "T1059.001"}


def test_empty_threshold_rule(make_stack):
    # No entities, no IDs, rejected Cypher: only chunks could fill the context.
    q = "Which threat actors use the most techniques?"
    low = make_stack(cypher=WRITE_CYPHER).retrieve(q)  # min_rerank_score 0.2
    top = next(float(x.split("=")[1]) for x in low.trace if x.startswith("rerank top="))
    assert top < 0.2 and low.context.empty and low.context.items == []
    assert "chunks kept=0" in "\n".join(low.trace)
    ok = make_stack(cypher=WRITE_CYPHER, min_rerank_score=0.0).retrieve(q)
    assert not ok.context.empty and set(kinds(ok)) == {"chunk"}


def test_low_chunks_do_not_empty_template_rows(full_small_stack):
    r = full_small_stack.retrieve("Are we exposed?")
    assert not r.analysis.entities and not r.analysis.ids
    assert not r.context.empty  # F2: emptiness is result-based


def test_failing_retriever_is_isolated(full_small_stack, monkeypatch):
    def boom(*a, **k):
        raise ClientError("boom")

    monkeypatch.setattr(router_mod, "local_context", boom)
    r = full_small_stack.retrieve("Profile APT29")
    assert r.route == "PROFILE"
    assert any(x.startswith("local_context failed: ClientError") for x in r.trace)
    assert not r.context.empty and texts(r)[0].startswith("actor_profile:")


def test_llm_failure_in_global_falls_back(full_small_stack, monkeypatch):
    def boom(*a, **k):
        raise LLMFailure("timeout")

    monkeypatch.setattr(router_mod, "global_search", boom)
    r = full_small_stack.retrieve("What are the main themes?")
    assert any(x.startswith("global_search failed: LLMFailure") for x in r.trace)
    assert "fallback=PROFILE" in r.trace and not r.context.empty


def test_programming_errors_surface(full_small_stack, monkeypatch):
    def boom(*a, **k):
        raise TypeError("bug")

    monkeypatch.setattr(router_mod, "local_context", boom)
    with pytest.raises(TypeError):
        full_small_stack.retrieve("Profile APT29")
