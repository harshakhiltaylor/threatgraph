import json

import pytest

from src.embed import HashEmbedder
from src.extract.models import (
    ChunkExtraction,
    ExtractedBehavior,
    ExtractedEntity,
    ExtractedRelation,
)
from src.extract.pipeline import ExtractionAborted, run_extraction
from src.extract.resolver import AliasIndex, Resolution
from src.extract.technique_linker import LinkDecision, LinkItem
from src.extract.writer import extraction_batch
from src.graph.embeddings import embed_nodes
from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.loader import load_batch
from src.ingest.pipeline import seed_reference_nodes
from src.llm import FakeLLM, LLMFailure
from src.schema import apply_schema

pytestmark = pytest.mark.integration

DOC_A, DOC_B, DOC_C = "doc:AA00-000A", "doc:AA00-000B", "doc:AA00-000C"
A0, A1, B0 = f"{DOC_A}#0", f"{DOC_A}#1", f"{DOC_B}#0"
IMPACT_TEXT = (
    "APT29 targets the healthcare sector. APT29 deployed Raspberry Robin. "
    "APT29 encrypted files on victim hosts. The CISA red team observed it."
)
CHUNKS = [
    (DOC_A, 0, "Initial access", "APT29 exploited a public-facing application. They ran T1059 scripts."),
    (DOC_A, 1, "Impact", IMPACT_TEXT),
    (DOC_A, 2, "Disclaimer", "The information in this report is provided as is. APT29."),
    (DOC_B, 0, "Overview", "Raspberry Robbin spread over USB drives."),
    *[(DOC_C, i, f"Section {i}", f"Old advisory text {i}.") for i in range(5)],
]  # fmt: skip
TECHS = {
    "T1190": "Exploit Public-Facing Application",
    "T1486": "Data Encrypted for Impact",
    "T1059": "Command and Scripting Interpreter",
}


def ent(name, type, description=""):
    return ExtractedEntity(name=name, type=type, description=description)


TARGETS = ExtractedRelation(
    source="APT29", type="TARGETS", target="healthcare",
    evidence="APT29 targets the healthcare sector", confidence="high",
)  # fmt: skip
ENCRYPT = ExtractedBehavior(
    actor_or_software="APT29", behavior="Encrypted files on victim hosts",
    evidence="encrypted files on victim hosts",
)  # fmt: skip
GOOD = ChunkExtraction(
    entities=[
        ent("APT29", "ThreatActor", "Russian SVR actor"),
        ent("healthcare", "Sector"),
        ent("the CISA red team", "ThreatActor", "assessors"),
    ],
    relations=[TARGETS],
    behaviors=[
        ENCRYPT,
        ExtractedBehavior(
            actor_or_software="the CISA red team",
            behavior="Observed it",
            evidence="observed it",
        ),
    ],
)
# a richer first extraction for redo tests: one more entity, relation and behaviour
RICH = ChunkExtraction(
    entities=[*GOOD.entities, ent("Raspberry Robin", "Malware", "USB worm")],
    relations=[
        TARGETS,
        ExtractedRelation(
            source="APT29",
            type="USES",
            target="Raspberry Robin",
            evidence="APT29 deployed Raspberry Robin",
            confidence="medium",
        ),
    ],
    behaviors=[ENCRYPT],
)
LEAN = ChunkExtraction(
    entities=[ent("APT29", "ThreatActor", "SVR actor"), ent("healthcare", "Sector")],
    relations=[TARGETS],
    behaviors=[],
)
EMPTY = ChunkExtraction(entities=[], relations=[], behaviors=[])


def make_llm(by_chunk: dict | None = None) -> FakeLLM:
    """FakeLLM answering ChunkExtraction per chunk uid (default: GOOD for A#1, else EMPTY);
    every link call maps behaviour 0 to T1486."""
    table = {A1: GOOD} if by_chunk is None else by_chunk

    def respond(system, user, schema):
        if schema is ChunkExtraction:
            for uid, value in table.items():
                if f"Passage {uid}:" in user:
                    return value
            return EMPTY
        if schema is LinkDecision:
            return LinkDecision(
                items=[LinkItem(index=0, technique_ids=["T1486"], rationale="x")]
            )
        return LLMFailure("http_error", f"unexpected schema {schema}")

    return FakeLLM(respond)


# F4: module-level helper. FakeLLM fails chunk 0 with LLMFailure("invalid_json"), ok for chunk 1.
fake_llm_fail_first = make_llm({A0: LLMFailure("invalid_json"), A1: GOOD})


@pytest.fixture
def seeded_corpus(db, tmp_settings):
    apply_schema(db, 32)
    seed_reference_nodes(db)
    b = GraphBatch()
    for uid, name in TECHS.items():
        b.nodes.append(NodeRow("Technique", uid, {"name": name, "description": name}))
    b.nodes.append(
        NodeRow("ThreatActor", "G0016", {"name": "APT29", "aliases": ["Cozy Bear"]})
    )
    b.nodes.append(
        NodeRow("Software", "S0001", {"name": "Collide Tool", "kind": "tool"})
    )
    b.nodes.append(
        NodeRow(
            "Document", DOC_A, {"title": "APT29 advisory", "published": "2024-05-01"}
        )
    )
    b.nodes.append(
        NodeRow("Document", DOC_B, {"title": "Other", "published": "2024-06-01"})
    )
    b.nodes.append(
        NodeRow("Document", DOC_C, {"title": "Old", "published": "2023-01-01"})
    )
    for doc, pos, heading, text in CHUNKS:
        uid = f"{doc}#{pos}"
        props = {"doc_uid": doc, "position": pos, "heading": heading, "text": text,
                 "token_count": len(text) // 4}  # fmt: skip
        b.nodes.append(NodeRow("Chunk", uid, props))
        b.edges.append(
            EdgeRow("HAS_CHUNK", ("Document", doc), ("Chunk", uid), "derived")
        )
    b.edges.append(EdgeRow("MENTIONS", ("Chunk", A0), ("Technique", "T1059"), "regex"))
    b.edges.append(
        EdgeRow("USES", ("ThreatActor", "G0016"), ("Technique", "T1486"), "attack")
    )
    load_batch(db, b)
    embed_nodes(db, HashEmbedder(32), ["Technique", "ThreatActor"])
    out = tmp_settings.data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    gold = {"AA00-000A": ["T1059", "T1190", "T1486"], "AA00-000B": [], "AA00-000C": []}
    (out / "gold_techniques.json").write_text(json.dumps(gold))
    lit = {"AA00-000A": ["T1059"], "AA00-000B": [], "AA00-000C": []}
    (out / "gold_text_ids.json").write_text(json.dumps(lit))
    return db


def run(settings, db, llm, **kw):
    return run_extraction(settings, db, llm, HashEmbedder(32), **kw)


def _user_prompts(llm: FakeLLM) -> list[str]:
    return [c["user"] for c in llm.calls if c["schema"] is ChunkExtraction]


def _stamped(db) -> list[str]:
    rows = db.run(
        "MATCH (d:Document) WHERE d.extracted_at IS NOT NULL RETURN d.uid AS u ORDER BY u"
    )
    return [r["u"] for r in rows]


def snapshot(db) -> dict:
    """LLM/derived edges, extracted nodes and every reported_descriptions list."""
    edges = db.run(
        "MATCH (a)-[r]->(b) WHERE 'llm' IN r.sources OR type(r) = 'DESCRIBES' "
        "OR (type(r) = 'USES' AND b:Technique) "
        "RETURN type(r) AS t, a.uid AS a, b.uid AS b, r.sources AS s, r.evidence AS e, "
        "r.support_count AS n, r.authoritative AS auth, r.evidence_text AS et"
    )
    nodes = db.run(
        "MATCH (n) WHERE n.extracted = true OR n.reported_descriptions IS NOT NULL "
        "RETURN n.uid AS uid, n.name AS name, n.kind AS kind, n.extracted AS x, "
        "n.reported_descriptions AS d"
    )
    return {
        "edges": sorted(
            (
                r["t"],
                r["a"],
                r["b"],
                tuple(sorted(r["s"])),
                tuple(sorted(r["e"] or [])),
                r["n"],
                r["auth"],
                r["et"],
            )
            for r in edges
        ),
        "nodes": sorted(
            (r["uid"], r["name"], r["kind"], r["x"], tuple(sorted(r["d"] or [])))
            for r in nodes
        ),
    }


# --- brief test (F4) ---


def test_pipeline_continues_after_failure(db, tmp_settings, seeded_corpus):
    stats = run_extraction(tmp_settings, db, fake_llm_fail_first, HashEmbedder(32))
    assert stats.failed == 1 and stats.chunks_ok >= 1
    assert stats.failed_reasons == {"invalid_json": 1}
    assert (
        db.run("MATCH ()-[r]->() WHERE 'llm' IN r.sources RETURN count(r) AS c")[0]["c"]
        > 0
    )


# --- writing ---


def test_pipeline_writes_relations_and_techniques(db, tmp_settings, seeded_corpus):
    stats = run(tmp_settings, db, make_llm())
    rows = db.run(
        "MATCH (a)-[r]->(b) WHERE 'llm' IN r.sources AND type(r) <> 'MENTIONS' "
        "RETURN type(r) AS t, a.uid AS a, b.uid AS b, r.sources AS s ORDER BY t, b"
    )
    assert [(r["t"], r["a"], r["b"], r["s"]) for r in rows] == [
        ("TARGETS", "G0016", "sector:healthcare-public-health", ["llm"]),
        ("USES", "G0016", "T1486", ["attack", "llm"]),
    ]
    actor = db.run(
        "MATCH (n {uid: 'G0016'}) RETURN n.name AS n, n.reported_descriptions AS d"
    )[0]
    assert actor == {"n": "APT29", "d": ["Russian SVR actor"]}
    d = db.run(
        "MATCH (d:Document)-[r:DESCRIBES]->(n) "
        "RETURN d.uid AS d, n.uid AS n, r.sources AS s, r.authoritative AS auth"
    )
    assert d == [{"d": DOC_A, "n": "G0016", "s": ["derived"], "auth": False}]
    # defender/author organisations never become actors (entity + behaviour dropped)
    assert stats.dropped_defender == 2
    assert (
        db.run("MATCH (n:ThreatActor) WHERE n.extracted = true RETURN n.uid AS u") == []
    )


def test_node_created_in_doc1_reused_in_doc2(db, tmp_settings, seeded_corpus):
    llm = make_llm(
        {A1: RICH, B0: ChunkExtraction(entities=[ent("Raspberry Robbin", "Malware", "spreads")],
                                       relations=[], behaviors=[])}
    )  # fmt: skip
    run(tmp_settings, db, llm)
    sw = db.run(
        "MATCH (n:Software) WHERE n.extracted = true "
        "RETURN n.uid AS u, n.name AS name, n.reported_descriptions AS d"
    )
    assert sw == [
        {
            "u": "sw:raspberry-robin",
            "name": "Raspberry Robin",
            "d": ["USB worm", "spreads"],
        }
    ]
    m = db.run(f"MATCH (:Chunk {{uid: '{B0}'}})-[:MENTIONS]->(n) RETURN n.uid AS u")
    assert m == [{"u": "sw:raspberry-robin"}]  # resolved via the index.add path (fuzzy)


def test_new_uid_collision_keeps_existing_node(db, seeded_corpus, chunk_fixture):
    index = AliasIndex.from_db(db)

    def collide(name, type, description=""):
        return Resolution(
            "S0001", "Software", "new", 0.0
        )  # "new" uid that already exists

    e = ChunkExtraction(
        entities=[ent("Collide", "Malware", "seen in the wild")],
        relations=[],
        behaviors=[],
    )
    load_batch(db, extraction_batch(chunk_fixture, e, collide, [], exists=index.has))
    n = db.run(
        "MATCH (n:Software {uid: 'S0001'}) "
        "RETURN n.name AS name, n.kind AS kind, n.extracted AS x, n.reported_descriptions AS d"
    )[0]
    assert n == {
        "name": "Collide Tool",
        "kind": "tool",
        "x": None,
        "d": ["seen in the wild"],
    }


# --- failures ---


def test_failed_chunk_document_not_stamped_and_retried(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, fake_llm_fail_first)
    assert _stamped(db) == [DOC_B, DOC_C]
    row = db.run(
        f"MATCH (d {{uid: '{DOC_A}'}}) RETURN d.extraction_failed_chunks AS f"
    )[0]
    assert row["f"] == [A0]
    retry = make_llm()
    stats = run(tmp_settings, db, retry)  # plain resume
    assert stats.docs == 1 and stats.failed == 0
    assert sorted(
        p.split("Passage ")[1].split(":\n")[0] for p in _user_prompts(retry)
    ) == [A0, A1]
    assert _stamped(db) == [DOC_A, DOC_B, DOC_C]
    row = db.run(
        f"MATCH (d {{uid: '{DOC_A}'}}) RETURN d.extraction_failed_chunks AS f"
    )[0]
    assert row["f"] is None


def test_consecutive_failures_abort(db, tmp_settings, seeded_corpus):
    fails = {f"{DOC_C}#{i}": LLMFailure("timeout") for i in range(5)}
    with pytest.raises(ExtractionAborted, match="5 consecutive transport"):
        run(tmp_settings, db, make_llm({A1: GOOD, **fails}))
    assert _stamped(db) == [DOC_A, DOC_B]  # finished documents stay stamped


def test_consecutive_content_failures_do_not_abort(db, tmp_settings, seeded_corpus):
    fails = {f"{DOC_C}#{i}": LLMFailure("invalid_json") for i in range(5)}
    stats = run(tmp_settings, db, make_llm({A1: GOOD, **fails}))
    assert stats.failed == 5 and stats.docs == 3
    assert _stamped(db) == [DOC_A, DOC_B]  # the bad document is left for a retry


def test_crash_after_clear_leaves_document_unstamped(
    db, tmp_settings, seeded_corpus, monkeypatch
):
    from src.extract import pipeline

    run(tmp_settings, db, make_llm())
    assert _stamped(db) == [DOC_A, DOC_B, DOC_C]

    def boom(*a, **k):
        raise RuntimeError("neo4j went away")

    monkeypatch.setattr(pipeline, "load_batch", boom)
    with pytest.raises(RuntimeError, match="went away"):
        run(tmp_settings, db, make_llm(), doc_uids=[DOC_A])
    monkeypatch.undo()
    assert _stamped(db) == [DOC_B, DOC_C]  # cleared, so no longer claims to be done
    retry = make_llm()
    stats = run(tmp_settings, db, retry)  # plain resume
    assert stats.docs == 1 and len(_user_prompts(retry)) == 2
    assert _stamped(db) == [DOC_A, DOC_B, DOC_C]


def test_fake_redo_never_clears_real_data(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, make_llm({A1: RICH}))
    before = snapshot(db)
    descs = db.run(
        f"MATCH (d {{uid: '{DOC_A}'}}) RETURN d.llm_descriptions AS e, d.extracted_at AS t"
    )
    stats = run(
        tmp_settings, db, make_llm({}), redo=True, mark_done=False
    )  # extracts nothing
    assert stats.docs == 3
    assert snapshot(db) == before
    assert (
        db.run(
            f"MATCH (d {{uid: '{DOC_A}'}}) RETURN d.llm_descriptions AS e, d.extracted_at AS t"
        )
        == descs
    )


def test_fake_run_leaves_describes_untouched(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, make_llm({A1: RICH}))
    # unstamp so a plain (non-redo) smoke run selects the document again
    db.run("MATCH (d:Document {uid: $u}) SET d.extracted_at = null", u=DOC_A)
    q = (
        "MATCH (d:Document)-[r:DESCRIBES]->(n) "
        "RETURN d.uid AS d, n.uid AS n, elementId(r) AS id, properties(r) AS p ORDER BY d"
    )
    before = db.run(q)
    assert [(r["d"], r["n"]) for r in before] == [(DOC_A, "G0016")]
    counts = db.run(
        "MATCH ()-[r]->() WHERE 'llm' IN r.sources RETURN elementId(r) AS id, r.support_count AS n"
    )
    stats = run(tmp_settings, db, make_llm({}), mark_done=False)
    assert stats.docs == 1
    assert db.run(q) == before  # same edge (elementId) and identical props
    assert (
        db.run(
            "MATCH ()-[r]->() WHERE 'llm' IN r.sources RETURN elementId(r) AS id, r.support_count AS n"
        )
        == counts
    )


def test_four_failures_with_success_between_do_not_abort(
    db, tmp_settings, seeded_corpus
):
    fails = {f"{DOC_C}#{i}": LLMFailure("timeout") for i in (0, 1, 3, 4)}
    stats = run(tmp_settings, db, make_llm({A1: GOOD, **fails}))
    assert stats.failed == 4 and DOC_C not in _stamped(db)


# --- selection ---


def test_boilerplate_heading_skipped(db, tmp_settings, seeded_corpus):
    llm = make_llm()
    stats = run(tmp_settings, db, llm)
    prompts = _user_prompts(llm)
    assert not any(f"{DOC_A}#2:" in p for p in prompts)
    assert len(prompts) == 8
    assert stats.skipped_boilerplate == 1 and stats.chunks_total == 8


def test_limit_counts_documents_gold_first(db, tmp_settings, seeded_corpus):
    stats = run(tmp_settings, db, make_llm(), limit=1)
    assert stats.docs == 1
    assert _stamped(db) == [DOC_A]  # gold docs first, though DOC_B is newer


def test_resume_skips_extracted_docs(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, make_llm())
    again = make_llm()
    stats = run(tmp_settings, db, again)
    assert stats.docs == 0 and _user_prompts(again) == []
    explicit = make_llm()
    stats = run(tmp_settings, db, explicit, doc_uids=[DOC_B])
    assert stats.docs == 1 and len(_user_prompts(explicit)) == 1
    stats = run(tmp_settings, db, make_llm(), redo=True)
    assert stats.docs == 3


def test_fake_mode_never_stamps_and_dim_mismatch_refused(
    db, tmp_settings, seeded_corpus
):
    stats = run(tmp_settings, db, make_llm(), mark_done=False)
    assert stats.docs == 3 and _stamped(db) == []
    with pytest.raises(ValueError, match="dimension 16"):
        run_extraction(tmp_settings, db, make_llm(), HashEmbedder(16))


# --- redo replaces ---


def test_redo_replaces_previous_contribution(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, make_llm({A1: RICH}))
    first = snapshot(db)
    assert (
        "sw:raspberry-robin",
        "Raspberry Robin",
        "malware",
        True,
        ("USB worm",),
    ) in first["nodes"]
    stats = run(tmp_settings, db, make_llm({A1: LEAN}), redo=True)
    assert stats.docs == 3
    after = snapshot(db)
    assert len(after["edges"]) < len(first["edges"]) and len(after["nodes"]) < len(
        first["nodes"]
    )
    hp = "sector:healthcare-public-health"
    assert after["edges"] == sorted(
        [
            ("DESCRIBES", DOC_A, "G0016", ("derived",), (), 1, False, None),
            ("MENTIONS", A1, "G0016", ("llm",), (A1,), 1, False, None),
            ("MENTIONS", A1, hp, ("llm",), (A1,), 1, False, None),
            (
                "TARGETS",
                "G0016",
                hp,
                ("llm",),
                (A1,),
                1,
                False,
                "APT29 targets the healthcare sector",
            ),
            # the authoritative edge loses only the llm contribution
            ("USES", "G0016", "T1486", ("attack",), (), 1, True, None),
        ]
    )
    # the orphaned extracted node is gone; run 1's description replaced by run 2's
    assert after["nodes"] == [("G0016", "APT29", None, None, ("SVR actor",))]


def test_identical_rewrite_is_idempotent(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, make_llm({A1: RICH}))
    first = snapshot(db)
    run(tmp_settings, db, make_llm({A1: RICH}), redo=True)
    assert snapshot(db) == first
    uses = [e for e in first["edges"] if e[:3] == ("USES", "G0016", "T1486")]
    assert uses == [("USES", "G0016", "T1486", ("attack", "llm"), (A1,), 2, True,
                     "encrypted files on victim hosts")]  # fmt: skip


# --- eval ---


def test_eval_json_shape(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, make_llm())
    ev = json.loads(
        (tmp_settings.data_dir / "processed" / "extraction_eval.json").read_text()
    )
    assert set(ev["per_doc"]) == {"AA00-000A"}  # empty-gold docs are not evaluated
    doc = ev["per_doc"]["AA00-000A"]
    # gold {T1059 (literal), T1190, T1486}; regex {T1059}; llm {T1486}
    assert (doc["combined"]["tp"], doc["combined"]["fp"], doc["combined"]["fn"]) == (
        2,
        0,
        1,
    )
    assert doc["combined"]["recall_nonliteral"] == pytest.approx(0.5)
    assert doc["regex_only"]["recall"] == pytest.approx(1 / 3)
    assert doc["regex_only"]["recall_nonliteral"] == 0.0
    assert doc["llm_only"]["tp"] == 1 and doc["llm_only"]["precision"] == 1.0
    for agg in ("micro", "macro"):
        assert set(ev[agg]) == {"combined", "regex_only", "llm_only"}
        assert {"precision", "recall", "f1"} <= set(ev[agg]["combined"])
    assert ev["macro"]["combined"]["recall_nonliteral"] == pytest.approx(0.5)
    assert ev["micro"]["combined"]["f1"] == pytest.approx(0.8)
    assert ev["docs_evaluated"] == 1
    assert ev["stats"]["failed"] == 0 and "dropped_ungrounded" in ev["stats"]


def test_fake_run_writes_separate_eval_file(db, tmp_settings, seeded_corpus):
    proc = tmp_settings.data_dir / "processed"
    run(tmp_settings, db, make_llm(), mark_done=False)  # smoke run
    assert (proc / "extraction_eval_fake.json").exists()
    assert not (proc / "extraction_eval.json").exists()
    run(tmp_settings, db, make_llm())
    assert (proc / "extraction_eval.json").exists()


def test_eval_with_no_documents_has_no_averages(db, tmp_settings, seeded_corpus):
    run(tmp_settings, db, make_llm(), doc_uids=[DOC_B])
    ev = json.loads(
        (tmp_settings.data_dir / "processed" / "extraction_eval.json").read_text()
    )
    assert ev["docs_evaluated"] == 0 and ev["micro"] is None and ev["macro"] is None


# --- PPR projection lifecycle ---


def _ppr_exists(db) -> bool:
    return bool(
        db.run("CALL gds.graph.exists('tg_ppr') YIELD exists RETURN exists")[0][
            "exists"
        ]
    )


def test_real_run_drops_ppr_projection(db, tmp_settings, seeded_corpus):
    db.run(
        "CALL gds.graph.project('tg_ppr', 'Document', '*') YIELD graphName RETURN graphName"
    )
    assert _ppr_exists(db)
    run(tmp_settings, db, make_llm({A1: RICH}))
    assert not _ppr_exists(db)


def test_fake_run_keeps_ppr_projection(db, tmp_settings, seeded_corpus):
    db.run(
        "CALL gds.graph.project('tg_ppr', 'Document', '*') YIELD graphName RETURN graphName"
    )
    try:
        run(tmp_settings, db, make_llm(), mark_done=False)
        assert _ppr_exists(db)
    finally:
        db.run("CALL gds.graph.drop('tg_ppr', false) YIELD graphName RETURN graphName")
