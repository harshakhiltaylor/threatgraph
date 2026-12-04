import pytest

from src.embed import HashEmbedder
from src.extract.resolver import Adjudication, AliasIndex, EntityResolver
from src.graph.embeddings import embed_nodes, embedding_text
from src.graphmodel import GraphBatch, NodeRow
from src.ingest.loader import load_batch
from src.llm import FakeLLM
from src.schema import apply_schema

pytestmark = pytest.mark.integration

SHARED = " ".join(f"shared{i}" for i in range(30))
OTHER = " ".join(f"other{i}" for i in range(30))


def _cos(emb, a, b):
    va, vb = emb.embed([a])[0], emb.embed([b])[0]
    return float(va @ vb)


def _load(db):
    apply_schema(db, 32)
    load_batch(
        db,
        GraphBatch(
            [
                NodeRow(
                    "ThreatActor",
                    "ta:one",
                    {"name": "Nightfall Mirage", "description": SHARED},
                ),
                NodeRow(
                    "ThreatActor",
                    "ta:two",
                    {"name": "Dusk Harbor", "description": SHARED},
                ),
                NodeRow("ThreatActor", "ta:far", {"name": "Far Away", "description": OTHER}),
            ],
            [],
        ),
    )
    embed_nodes(db, HashEmbedder(32), ["ThreatActor"])


def _query_text(name):
    return embedding_text("ThreatActor", {"name": name, "description": SHARED})


def test_embedding_one_candidate(db):
    _load(db)
    emb = HashEmbedder(32)
    # preconditions: the hash embedder separates what the test assumes
    assert (
        _cos(
            emb,
            _query_text("Eclipse Quarry"),
            embedding_text("ThreatActor", {"name": "Nightfall Mirage", "description": SHARED}),
        )
        >= 0.88
    )
    assert (
        _cos(
            emb,
            _query_text("Eclipse Quarry"),
            embedding_text("ThreatActor", {"name": "Far Away", "description": OTHER}),
        )
        < 0.88
    )
    db.run("MATCH (n:ThreatActor {uid:'ta:two'}) DETACH DELETE n")
    llm = FakeLLM({"Adjudication": Adjudication(choice=None)})
    res = EntityResolver(db, emb, llm, None, AliasIndex.from_db(db))
    r = res.resolve("Eclipse Quarry", "ThreatActor", SHARED)
    assert (r.uid, r.method) == ("ta:one", "embedding")
    assert r.score >= 0.88 and llm.calls == []


def test_embedding_two_candidates_use_llm(db):
    _load(db)
    llm = FakeLLM({"Adjudication": Adjudication(choice="ta:two")})
    res = EntityResolver(db, HashEmbedder(32), llm, None, AliasIndex.from_db(db))
    r = res.resolve("Eclipse Quarry", "ThreatActor", SHARED)
    assert (r.uid, r.method) == ("ta:two", "llm")
    assert len(llm.calls) == 1


def test_from_db_reads_names_and_aliases(db):
    apply_schema(db, 32)
    load_batch(
        db,
        GraphBatch(
            [NodeRow("ThreatActor", "G1", {"name": "Alpha", "aliases": ["Beta One"]})],
            [],
        ),
    )
    idx = AliasIndex.from_db(db)
    assert idx.lookup("ThreatActor", "alpha") == {"G1"}
    assert idx.lookup("ThreatActor", "Beta-One") == {"G1"}
    assert idx.lookup("Software", "alpha") == set()
