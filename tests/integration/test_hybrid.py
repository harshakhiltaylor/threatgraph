import pytest

from src.embed import HashEmbedder
from src.graph.embeddings import embed_nodes, vector_query
from src.graphmodel import GraphBatch, NodeRow
from src.ingest.loader import load_batch
from src.retrieve.hybrid import (
    fulltext_search,
    hybrid_chunks,
    hybrid_entities,
    vector_search,
)
from src.schema import apply_schema

pytestmark = pytest.mark.integration

TEXTS = {
    "d#cve": "Exploitation of CVE-2024-3400 in PAN-OS GlobalProtect was observed.",
    "d#t1566": "Adversaries used spearphishing T1566.001 attachments for access.",
    "d#misc": "Ransomware encryption impacted backups and servers.",
}


class _Seed:
    cve_chunk_uid = "d#cve"
    t1566_chunk_uid = "d#t1566"


@pytest.fixture
def seeded_chunks(db):
    apply_schema(db, 32)
    rows = [
        NodeRow("Chunk", u, {"doc_uid": "d", "text": t, "heading": "h"})
        for u, t in TEXTS.items()
    ]
    rows.append(
        NodeRow(
            "ThreatActor",
            "ta1",
            {"name": "APT29", "description": "Cozy Bear espionage actor"},
        )
    )
    rows.append(
        NodeRow(
            "Software",
            "sw1",
            {"name": "Zorblax", "description": "credential harvesting macro loader"},
        )
    )
    load_batch(db, GraphBatch(rows, []))
    embed_nodes(db, HashEmbedder(32), ["Chunk", "ThreatActor", "Software"])
    return _Seed()


@pytest.mark.parametrize(
    "q", ["CVE-2024-3400", "T1566.001", 'say "hi"', "a/b", "APT29 AND (Cozy", "NOT"]
)
def test_fulltext_escapes_special_chars(db, seeded_chunks, q):
    hits = fulltext_search(db, q, "chunk_text")
    assert isinstance(hits, list)
    if q == "CVE-2024-3400":
        assert seeded_chunks.cve_chunk_uid in [h.uid for h in hits]
    if q == "T1566.001":
        assert seeded_chunks.t1566_chunk_uid in [h.uid for h in hits]


def test_fulltext_hit_fields(db, seeded_chunks):
    h = fulltext_search(db, "CVE-2024-3400", "chunk_text")[0]
    assert (
        h.label == "Chunk" and h.source == "ft:chunk_text" and "CVE-2024-3400" in h.text
    )
    e = fulltext_search(db, "APT29", "entity_names")[0]
    assert e.label == "ThreatActor" and e.text.startswith("APT29: Cozy")


def test_vector_search_chunks(db, seeded_chunks):
    hits = vector_search(db, HashEmbedder(32), TEXTS["d#misc"], "chunk_emb", k=3)
    # Query text == stored embedding text, so the true cosine is exactly 1. Neo4j 5.26 vector
    # indexes default to vector.quantization.enabled=true (confirmed via SHOW INDEXES); the
    # lossy quantized scores deviate slightly, more with few/clustered vectors (1 chunk:
    # raw 0.99998; these 3 chunks: cosine 0.9944). The 2*s-1 conversion itself is exact.
    raw = vector_query(
        db, "chunk_emb", HashEmbedder(32).embed([TEXTS["d#misc"]])[0], 1
    )[0][1]
    assert raw > 0.99
    assert hits[0].uid == "d#misc" and hits[0].score == pytest.approx(2 * raw - 1)
    assert hits[0].score == pytest.approx(1.0, abs=0.01)
    assert hits[0].source == "vec:chunk_emb"


def test_hybrid_finds_exact_id(db, seeded_chunks):
    hits = hybrid_chunks(db, HashEmbedder(32), "CVE-2024-3400")
    assert hits[0].uid == seeded_chunks.cve_chunk_uid


def test_hybrid_entities(db, seeded_chunks):
    hits = hybrid_entities(db, HashEmbedder(32), "APT29")
    assert hits and hits[0].uid == "ta1"


def test_hybrid_entities_vector_only_hit(db, seeded_chunks):
    q = "credential harvesting macro loader"
    assert "sw1" not in [h.uid for h in fulltext_search(db, q, "entity_names")]
    hits = hybrid_entities(db, HashEmbedder(32), q)
    sw = next(h for h in hits if h.uid == "sw1")
    assert sw.source.startswith("vec:software_emb") and "ft:" not in sw.source
