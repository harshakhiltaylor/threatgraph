import json
from pathlib import Path

import pytest

from src.corpus.chunk import run_corpus
from src.embed import HashEmbedder
from src.graph.embeddings import embed_nodes, vector_query
from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.loader import load_batch
from src.schema import apply_schema

pytestmark = pytest.mark.integration
FIX = Path(__file__).parent.parent / "fixtures"
URL = "https://www.cisa.gov/news-events/cybersecurity-advisories/aa24-193a"


def test_embed_nodes(db):
    apply_schema(db, 32)
    load_batch(
        db, GraphBatch([NodeRow("Chunk", "d#0", {"text": "spearphishing link"})], [])
    )
    assert embed_nodes(db, HashEmbedder(32), ["Chunk"]) == 1
    assert embed_nodes(db, HashEmbedder(32), ["Chunk"]) == 0
    assert (
        db.run(
            "CALL db.index.vector.queryNodes('chunk_emb', 1, $v) YIELD node RETURN node.uid AS u",
            v=HashEmbedder(32).embed(["spearphishing"])[0].tolist(),
        )[0]["u"]
        == "d#0"
    )


def test_embed_nodes_batches_and_all_mode(db):
    apply_schema(db, 32)
    rows = [NodeRow("Chunk", f"d#{i}", {"text": f"text {i}"}) for i in range(5)]
    load_batch(db, GraphBatch(rows, []))
    assert embed_nodes(db, HashEmbedder(32), ["Chunk"], batch=2) == 5
    assert (
        embed_nodes(db, HashEmbedder(32), ["Chunk"], batch=2, only_missing=False) == 5
    )
    with pytest.raises(ValueError):
        embed_nodes(db, HashEmbedder(32), ["Bogus`) DETACH DELETE (n"])


def test_vector_query_orders_and_validates(db):
    apply_schema(db, 32)
    emb = HashEmbedder(32)
    texts = {
        "c#0": "spearphishing link attachment",
        "c#1": "ransomware encryption impact",
    }
    load_batch(
        db, GraphBatch([NodeRow("Chunk", u, {"text": t}) for u, t in texts.items()], [])
    )
    embed_nodes(db, emb, ["Chunk"])
    q = emb.embed(["spearphishing link"])[0]
    hits = vector_query(db, "chunk_emb", q, 2)
    sims = {u: float(q @ emb.embed([t])[0]) for u, t in texts.items()}
    assert [u for u, _ in hits] == sorted(sims, key=sims.get, reverse=True)
    assert hits[0][1] >= hits[1][1]
    with pytest.raises(ValueError):
        vector_query(db, "chunk_emb') YIELD node RETURN 1 //", q, 1)
    with pytest.raises(ValueError):
        vector_query(db, "nope_emb", q, 1)


def test_technique_procedures_injected(db):
    apply_schema(db, 32)
    emb = HashEmbedder(32)
    nodes = [NodeRow("Technique", "T1", {"name": "Alpha"})]
    nodes += [NodeRow("Software", f"S{i}", {"name": f"Tool{i}"}) for i in range(5)]
    procs = [
        "zzproc1",
        "zzproc2",
        "zzproc3",
        "zzproc4",
        "",
    ]  # one USES edge per software
    edges = [
        EdgeRow(
            "USES",
            ("Software", f"S{i}"),
            ("Technique", "T1"),
            "attack",
            {"procedure": p},
        )
        for i, p in enumerate(procs)
    ]
    load_batch(db, GraphBatch(nodes, edges))
    seen: list[str] = []

    class Spy:
        dim = 32

        def embed(self, texts):
            seen.extend(texts)
            return emb.embed(texts)

    assert embed_nodes(db, Spy(), ["Technique"]) == 1
    assert sum(f"zzproc{i}" in seen[0] for i in range(1, 5)) == 3  # first 3 non-empty
    got = db.run(
        "MATCH (t:Technique {uid:'T1'}) RETURN t.embedding AS e, t._procedures AS p"
    )[0]
    assert got["p"] is None  # injected prop is not persisted
    assert len(got["e"]) == 32


def test_run_corpus_offline(db, db_settings, tmp_path, respx_mock):
    apply_schema(db, 32)
    known = [NodeRow("Technique", "T1003.006", {"name": "DCSync"}),
             NodeRow("Vulnerability", "CVE-2022-21587", {"description": "oracle"})]  # fmt: skip
    load_batch(db, GraphBatch(known, []))
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    route = respx_mock.get(URL).respond(text=(FIX / "cisa_aa_sample.html").read_text())
    respx_mock.get(url__regex=r".*aa99-999a$").respond(status_code=404)
    res = run_corpus(
        s, db, HashEmbedder(32), urls=[URL, URL.replace("aa24-193a", "aa99-999a")]
    )
    assert route.call_count == 1
    assert res["documents"] == 1 and res["skipped"] == 1 and res["chunks"] >= 3
    assert res["mentions"] >= 2 and res["embedded"]["Chunk"] == res["chunks"]
    assert res["embedded"]["Technique"] >= 1
    n_chunks = db.run(
        "MATCH (:Document {uid:'doc:AA24-193A'})-[:HAS_CHUNK]->(c) RETURN count(c) AS n"
    )
    assert n_chunks[0]["n"] == res["chunks"]
    chain = db.run("MATCH (:Chunk)-[r:NEXT_CHUNK]->(:Chunk) RETURN count(r) AS n")[0][
        "n"
    ]
    assert chain == res["chunks"] - 1
    doc = db.run("MATCH (d:Document) RETURN d.published AS p, d.gold_techniques AS g")[
        0
    ]
    assert doc["p"] == "2024-07-11" and "T1003.006" in doc["g"]
    gold = json.loads(
        (tmp_path / "data" / "processed" / "gold_techniques.json").read_text()
    )
    assert "AA24-193A" in gold and gold["AA24-193A"] == ["T1003.006"]
    # rerun is idempotent: nothing new to embed
    res2 = run_corpus(s, db, HashEmbedder(32), urls=[URL])
    assert sum(res2["embedded"].values()) == 0
