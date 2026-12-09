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


MID = " ".join(f"mid{i}" for i in range(16))
BIG = " ".join(f"big{i}" for i in range(150))


def _load(db, shared=SHARED):
    apply_schema(db, 32)
    load_batch(
        db,
        GraphBatch(
            [
                NodeRow(
                    "ThreatActor",
                    "ta:one",
                    {"name": "Nightfall Mirage", "description": shared},
                ),
                NodeRow(
                    "ThreatActor",
                    "ta:two",
                    {"name": "Dusk Harbor", "description": shared},
                ),
                NodeRow(
                    "ThreatActor", "ta:far", {"name": "Far Away", "description": OTHER}
                ),
            ],
            [],
        ),
    )
    embed_nodes(db, HashEmbedder(32), ["ThreatActor"])
    db.run(
        "MATCH (n:ThreatActor {uid:'ta:two'}) DETACH DELETE n"
    )  # leave one near node


def _restore_two(db):
    load_batch(
        db,
        GraphBatch(
            [
                NodeRow(
                    "ThreatActor",
                    "ta:two",
                    {"name": "Dusk Harbor", "description": SHARED},
                )
            ],
            [],
        ),
    )
    embed_nodes(db, HashEmbedder(32), ["ThreatActor"])


def _q(name, desc):
    return embedding_text("ThreatActor", {"name": name, "description": desc})


def test_embedding_single_high_cosine_accepted_without_llm(db):
    _load(db, BIG)
    emb = HashEmbedder(32)
    near = _cos(emb, _q("Eclipse Quarry", BIG), _q("Nightfall Mirage", BIG))
    assert near >= 0.95
    assert _cos(emb, _q("Eclipse Quarry", BIG), _q("Far Away", OTHER)) < 0.88
    llm = FakeLLM({"Adjudication": Adjudication(choice=None)})
    res = EntityResolver(db, emb, llm, None, AliasIndex.from_db(db))
    r = res.resolve("Eclipse Quarry", "ThreatActor", BIG)
    assert (r.uid, r.method) == ("ta:one", "embedding")
    assert r.score >= 0.95 and llm.calls == []


@pytest.mark.parametrize("choice,method", [("ta:one", "llm"), (None, "new")])
def test_embedding_single_mid_cosine_is_adjudicated(db, choice, method):
    _load(db, MID)
    emb = HashEmbedder(32)
    c = _cos(emb, _q("Eclipse Quarry", MID), _q("Nightfall Mirage", MID))
    assert 0.88 <= c < 0.95
    llm = FakeLLM({"Adjudication": Adjudication(choice=choice)})
    res = EntityResolver(db, emb, llm, None, AliasIndex.from_db(db))
    r = res.resolve("Eclipse Quarry", "ThreatActor", MID)
    assert r.method == method
    assert len(llm.calls) == 1


def test_embedding_two_candidates_use_llm(db):
    _load(db)
    _restore_two(db)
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
