import json

import pytest

from src.embed import HashEmbedder
from src.extract.models import (
    ChunkExtraction,
    ExtractedBehavior,
    ExtractedEntity,
    ExtractedRelation,
)
from src.extract.pipeline import run_extraction
from src.extract.technique_linker import LinkDecision, LinkItem
from src.graph.embeddings import embed_nodes
from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.loader import load_batch
from src.ingest.pipeline import seed_reference_nodes
from src.llm import FakeLLM, LLMFailure
from src.schema import apply_schema

pytestmark = pytest.mark.integration

DOC_A, DOC_B = "doc:AA00-000A", "doc:AA00-000B"
CHUNKS = [
    (DOC_A, 0, "Initial access", "APT29 exploited a public-facing application. They ran T1059 scripts."),
    (DOC_A, 1, "Impact", "APT29 targets the healthcare sector. APT29 encrypted files on victim hosts."),
    (DOC_A, 2, "Disclaimer", "The information in this report is provided as is. APT29."),
    (DOC_B, 0, "Overview", "Nothing to see here."),
]
TECHS = {
    "T1190": "Exploit Public-Facing Application",
    "T1486": "Data Encrypted for Impact",
    "T1059": "Command and Scripting Interpreter",
}

GOOD = ChunkExtraction(
    entities=[
        ExtractedEntity(name="APT29", type="ThreatActor", description="Russian SVR actor"),
        ExtractedEntity(name="healthcare", type="Sector", description=""),
    ],
    relations=[
        ExtractedRelation(
            source="APT29",
            type="TARGETS",
            target="healthcare",
            evidence="APT29 targets the healthcare sector",
            confidence="high",
        )
    ],
    behaviors=[
        ExtractedBehavior(
            actor_or_software="APT29",
            behavior="Encrypted files on victim hosts",
            evidence="encrypted files on victim hosts",
        )
    ],
)
EMPTY = ChunkExtraction(entities=[], relations=[], behaviors=[])


def _respond(system, user, schema):
    if schema is ChunkExtraction:
        if f"{DOC_A}#0:" in user:
            return LLMFailure("invalid_json")
        if f"{DOC_A}#1:" in user:
            return GOOD
        return EMPTY
    if schema is LinkDecision:
        return LinkDecision(items=[LinkItem(index=0, technique_ids=["T1486"], rationale="encrypt")])
    return LLMFailure("http_error", f"unexpected schema {schema}")


def make_llm() -> FakeLLM:
    return FakeLLM(_respond)


# F4: module-level helper. FakeLLM fails chunk 0 with LLMFailure("invalid_json"), ok for chunk 1.
fake_llm_fail_first = make_llm()


@pytest.fixture
def seeded_corpus(db, tmp_settings):
    apply_schema(db, 32)
    seed_reference_nodes(db)
    b = GraphBatch()
    for uid, name in TECHS.items():
        b.nodes.append(NodeRow("Technique", uid, {"name": name, "description": name}))
    b.nodes.append(NodeRow("ThreatActor", "G0016", {"name": "APT29", "aliases": ["Cozy Bear"]}))
    b.nodes.append(
        NodeRow("Document", DOC_A, {"title": "APT29 advisory", "published": "2024-05-01"})
    )
    b.nodes.append(NodeRow("Document", DOC_B, {"title": "Other", "published": "2024-06-01"}))
    for doc, pos, heading, text in CHUNKS:
        uid = f"{doc}#{pos}"
        b.nodes.append(
            NodeRow(
                "Chunk",
                uid,
                {"doc_uid": doc, "position": pos, "heading": heading, "text": text,
                 "token_count": len(text) // 4},
            )
        )
        b.edges.append(EdgeRow("HAS_CHUNK", ("Document", doc), ("Chunk", uid), "derived"))
    b.edges.append(EdgeRow("MENTIONS", ("Chunk", f"{DOC_A}#0"), ("Technique", "T1059"), "regex"))
    load_batch(db, b)
    embed_nodes(db, HashEmbedder(32), ["Technique", "ThreatActor"])
    out = tmp_settings.data_dir / "processed"
    out.mkdir(parents=True, exist_ok=True)
    gold = {"AA00-000A": ["T1059", "T1190", "T1486"], "AA00-000B": []}
    (out / "gold_techniques.json").write_text(json.dumps(gold))
    (out / "gold_text_ids.json").write_text(json.dumps({"AA00-000A": ["T1059"], "AA00-000B": []}))
    return db


def _user_prompts(llm: FakeLLM) -> list[str]:
    return [c["user"] for c in llm.calls if c["schema"] is ChunkExtraction]


def test_pipeline_continues_after_failure(db, tmp_settings, seeded_corpus):
    stats = run_extraction(tmp_settings, db, fake_llm_fail_first, HashEmbedder(32))
    assert stats.failed == 1 and stats.chunks_ok >= 1
    assert stats.failed_reasons == {"invalid_json": 1}
    assert db.run("MATCH ()-[r]->() WHERE 'llm' IN r.sources RETURN count(r) AS c")[0]["c"] > 0


def test_pipeline_writes_relations_and_techniques(db, tmp_settings, seeded_corpus):
    run_extraction(tmp_settings, db, make_llm(), HashEmbedder(32))
    rows = db.run(
        "MATCH (a)-[r]->(b) WHERE 'llm' IN r.sources AND type(r) <> 'MENTIONS' "
        "RETURN type(r) AS t, a.uid AS a, b.uid AS b ORDER BY t, b"
    )
    assert [(r["t"], r["a"], r["b"]) for r in rows] == [
        ("TARGETS", "G0016", "sector:healthcare-public-health"),
        ("USES", "G0016", "T1486"),
    ]
    actor = db.run("MATCH (n {uid: 'G0016'}) RETURN n.name AS n, n.reported_descriptions AS d")[0]
    assert actor == {"n": "APT29", "d": ["Russian SVR actor"]}
    d = db.run(
        "MATCH (d:Document)-[r:DESCRIBES]->(n) RETURN d.uid AS d, n.uid AS n, r.sources AS s"
    )
    assert d == [{"d": DOC_A, "n": "G0016", "s": ["derived"]}]


def test_boilerplate_heading_skipped(db, tmp_settings, seeded_corpus):
    llm = make_llm()
    stats = run_extraction(tmp_settings, db, llm, HashEmbedder(32))
    prompts = _user_prompts(llm)
    assert not any(f"{DOC_A}#2:" in p for p in prompts)
    assert len(prompts) == 3
    assert stats.skipped_boilerplate == 1 and stats.chunks_total == 3


def test_limit_counts_documents_gold_first(db, tmp_settings, seeded_corpus):
    stats = run_extraction(tmp_settings, db, make_llm(), HashEmbedder(32), limit=1)
    assert stats.docs == 1
    done = db.run("MATCH (d:Document) WHERE d.extracted_at IS NOT NULL RETURN d.uid AS u")
    assert [r["u"] for r in done] == [DOC_A]  # gold docs first, though DOC_B is newer


def test_resume_skips_extracted_docs(db, tmp_settings, seeded_corpus):
    run_extraction(tmp_settings, db, make_llm(), HashEmbedder(32))
    again = make_llm()
    stats = run_extraction(tmp_settings, db, again, HashEmbedder(32))
    assert stats.docs == 0 and _user_prompts(again) == []
    explicit = make_llm()
    stats = run_extraction(tmp_settings, db, explicit, HashEmbedder(32), doc_uids=[DOC_B])
    assert stats.docs == 1 and len(_user_prompts(explicit)) == 1
    redo = make_llm()
    stats = run_extraction(tmp_settings, db, redo, HashEmbedder(32), redo=True)
    assert stats.docs == 2


def test_eval_json_shape(db, tmp_settings, seeded_corpus):
    run_extraction(tmp_settings, db, make_llm(), HashEmbedder(32))
    ev = json.loads((tmp_settings.data_dir / "processed" / "extraction_eval.json").read_text())
    assert set(ev["per_doc"]) == {"AA00-000A"}  # empty-gold docs are not evaluated
    doc = ev["per_doc"]["AA00-000A"]
    # gold {T1059 (literal), T1190, T1486}; regex {T1059}; llm {T1486}
    assert (doc["combined"]["tp"], doc["combined"]["fp"], doc["combined"]["fn"]) == (2, 0, 1)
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
    assert ev["stats"]["failed"] == 1 and "dropped_ungrounded" in ev["stats"]
