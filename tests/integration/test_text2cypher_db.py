import pytest

from src.retrieve.schema_doc import FEW_SHOTS
from src.retrieve.text2cypher import FORBIDDEN, CypherDraft, Text2Cypher, check_cypher

pytestmark = pytest.mark.integration


@pytest.fixture
def make_t2c_db(db, make_fake_llm, settings):
    def build(cypher, **kw):
        fake = make_fake_llm([CypherDraft(cypher=cypher)])
        return Text2Cypher(db, fake, settings, **kw), fake

    return build


def test_empty_result_no_retry(small_graph, make_t2c_db):
    t2c, fake = make_t2c_db("MATCH (t:Technique {uid:'T0000'}) RETURN t.uid")
    r = t2c.run("q")
    assert r.status == "empty" and len(fake.calls) == 1


def test_repair_once_then_invalid(small_graph, make_t2c_db):
    t2c, fake = make_t2c_db("MATCH (n RETURN n")
    r = t2c.run("q")
    assert r.status == "invalid" and len(fake.calls) == 2


def test_ok_rows(small_graph, make_t2c_db):
    t2c, _ = make_t2c_db("MATCH (a:ThreatActor) RETURN a.uid AS uid ORDER BY uid")
    r = t2c.run("q")
    assert r.status == "ok" and [x["uid"] for x in r.rows] == ["G0001", "G0002"]


def test_read_mode_blocks_writes(db):
    with pytest.raises(Exception):  # noqa: B017 - any driver error
        db.run_read("CREATE (:X)")


def test_tiny_timeout_is_error_in_execution(small_graph, db, make_fake_llm, settings):
    calls = []
    real = db.run_read

    def spy(q, **kw):
        calls.append(q)
        return real(q, **kw)

    db.run_read = spy
    fake = make_fake_llm(
        [
            CypherDraft(
                cypher="UNWIND range(1, 100000000) AS i WITH i WHERE i % 7 = 0 RETURN count(i) AS c"
            )
        ]
    )
    r = Text2Cypher(db, fake, settings, timeout_s=0.3).run("q")
    assert r.status == "error" and len(fake.calls) == 1
    assert (
        len(calls) == 2
        and calls[0].startswith("EXPLAIN")
        and not calls[1].startswith("EXPLAIN")
    )


@pytest.mark.parametrize(
    "fs", [f for f in FEW_SHOTS if f.cypher], ids=lambda f: f.question[:30]
)
def test_few_shots_explain(small_graph, db, fs):
    assert not FORBIDDEN.search(fs.cypher) and check_cypher(fs.cypher) is None
    db.run_read("EXPLAIN " + fs.cypher)
