import pytest

from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.loader import load_batch
from src.schema import apply_schema

pytestmark = pytest.mark.integration

USES = ("ThreatActor", "G0016"), ("Technique", "T1190")


def _base():
    return GraphBatch(
        [
            NodeRow(
                "ThreatActor", "G0016", {"name": "APT29", "aliases": ["Cozy Bear"]}
            ),
            NodeRow(
                "Technique", "T1190", {"name": "Exploit Public-Facing Application"}
            ),
        ],
        [EdgeRow("USES", *USES, "attack", {"procedure": "x"})],
    )


def test_idempotent_and_provenance(db):
    apply_schema(db, 32)
    b = _base()
    load_batch(db, b)
    load_batch(db, b)
    assert db.run("MATCH (n) RETURN count(n) AS c")[0]["c"] == 2
    llm = GraphBatch(
        [NodeRow("ThreatActor", "G0016", {"aliases": ["Midnight Blizzard"]})],
        [
            EdgeRow(
                "USES", *USES, "llm", {"procedure": "OVERWRITE"}, 0.7, ("doc:AA1#0",)
            )
        ],
    )
    load_batch(db, llm)
    q = (
        "MATCH (:ThreatActor)-[r:USES]->() RETURN r.sources AS s, r.support_count AS c,"
        " r.procedure AS p, r.evidence AS e, r.authoritative AS a"
    )
    r = db.run(q)[0]
    assert r == {
        "s": ["attack", "llm"],
        "c": 2,
        "p": "x",
        "e": ["doc:AA1#0"],
        "a": True,
    }
    assert set(db.run("MATCH (n {uid:'G0016'}) RETURN n.aliases AS a")[0]["a"]) == {
        "Cozy Bear",
        "Midnight Blizzard",
    }
    n = db.run("MATCH (n {uid:'G0016'}) RETURN n.name AS n, n.aliases_text AS t")[0]
    assert n["n"] == "APT29"
    assert set(n["t"].split(" | ")) == {"Cozy Bear", "Midnight Blizzard"}
    # reload of same llm batch is idempotent
    load_batch(db, llm)
    assert db.run(q)[0] == r


def test_reported_descriptions_union(db):
    apply_schema(db, 32)

    def b(d):
        return GraphBatch(
            [NodeRow("ThreatActor", "ta:x", {"reported_descriptions": [d]})], []
        )

    load_batch(db, b("one"))
    load_batch(db, b("two"))
    load_batch(db, b("two"))
    got = db.run("MATCH (n {uid:'ta:x'}) RETURN n.reported_descriptions AS d")[0]["d"]
    assert sorted(got) == ["one", "two"]


def test_llm_support_count_from_new_evidence(db):
    apply_schema(db, 32)
    load_batch(db, _base())

    def llm(ev):
        return GraphBatch([], [EdgeRow("USES", *USES, "llm", {}, 0.5, (ev,))])

    for ev in ("doc:A#0", "doc:B#1", "doc:B#1"):
        load_batch(db, llm(ev))
    r = db.run(
        "MATCH ()-[r:USES]->() RETURN r.support_count AS c, r.evidence AS e, r.confidence AS k"
    )[0]
    assert r["c"] == 3
    assert sorted(r["e"]) == ["doc:A#0", "doc:B#1"]
    assert r["k"] == 1.0


def test_llm_only_edge_not_authoritative_and_underscore_skipped(db):
    apply_schema(db, 32)
    nodes = [
        NodeRow("ThreatActor", "ta:y", {"name": "Y", "_tmp": 1}),
        NodeRow("Technique", "T1", {"name": "t"}),
    ]
    e = EdgeRow(
        "USES",
        ("ThreatActor", "ta:y"),
        ("Technique", "T1"),
        "llm",
        {"k": 1},
        0.9,
        ("c#0",),
    )
    load_batch(db, GraphBatch(nodes, [e]))
    r = db.run(
        "MATCH ()-[r:USES]->() RETURN r.authoritative AS a, r.k AS k, r.support_count AS c"
    )[0]
    assert r == {"a": False, "k": 1, "c": 1}
    assert db.run("MATCH (n {uid:'ta:y'}) RETURN n._tmp AS t")[0]["t"] is None


def test_counts_edges_actually_written_and_normalizes(db):
    apply_schema(db, 32)
    b = _base()
    b.nodes.append(
        NodeRow("ThreatActor", "G0016", {"aliases": ["cozy bear", "The Dukes"]})
    )
    b.edges.append(EdgeRow("USES", *USES, "attack", {"procedure": "dup"}))
    b.edges.append(
        EdgeRow("USES", ("ThreatActor", "G0016"), ("Technique", "T9999"), "attack")
    )
    counts = load_batch(db, b)
    assert counts == {"ThreatActor": 1, "Technique": 1, "USES": 1}
    r = db.run(
        "MATCH (n {uid:'G0016'})-[r:USES]->() RETURN n.aliases AS a, r.support_count AS c, r.procedure AS p"
    )
    assert r == [{"a": ["Cozy Bear", "The Dukes"], "c": 1, "p": "x"}]


def test_same_edge_from_two_sources_in_one_batch(db):
    apply_schema(db, 32)
    b = _base()
    b.edges.append(
        EdgeRow(
            "USES", *USES, "llm", {"procedure": "OVERWRITE", "extra": 1}, 0.7, ("c#0",)
        )
    )
    b.edges.append(EdgeRow("USES", *USES, "misp"))
    assert load_batch(db, b)["USES"] == 1
    q = "MATCH ()-[r:USES]->() RETURN r.sources AS s, r.support_count AS c, r.procedure AS p, r.extra AS x"
    assert db.run(q) == [{"s": ["attack", "llm", "misp"], "c": 3, "p": "x", "x": 1}]
    load_batch(db, b)
    assert db.run(q) == [{"s": ["attack", "llm", "misp"], "c": 3, "p": "x", "x": 1}]


def test_schema_idempotent_and_indexes(db):
    apply_schema(db, 32)
    apply_schema(db, 32)
    names = {r["name"] for r in db.run("SHOW INDEXES YIELD name RETURN name")}
    assert {"entity_names", "chunk_text", "technique_emb", "community_emb"} <= names
    assert db.run("SHOW CONSTRAINTS YIELD name RETURN count(name) AS c")[0]["c"] == 20


def test_edge_updated_at_set_on_create_and_source_change_only(db):
    apply_schema(db, 32)
    q = "MATCH (:ThreatActor)-[r:USES]->() RETURN r.updated_at AS t"
    assert db.run(q) == []
    load_batch(db, _base())
    t1 = db.run(q)[0]["t"]
    assert t1 is not None
    # identical re-load: unchanged
    load_batch(db, _base())
    assert db.run(q)[0]["t"] == t1
    # new source: updated_at moves forward
    other = GraphBatch(
        [],
        [EdgeRow("USES", *USES, "llm", {}, 0.7, ("doc:AA1#0",))],
    )
    load_batch(db, other)
    t2 = db.run(q)[0]["t"]
    assert t2 > t1
    # re-load of the same llm batch: unchanged
    load_batch(db, other)
    assert db.run(q)[0]["t"] == t2
    # caller props cannot set it
    load_batch(
        db, GraphBatch([], [EdgeRow("USES", *USES, "attack", {"updated_at": "x"})])
    )
    assert db.run(q)[0]["t"] == t2
