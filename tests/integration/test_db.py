import pytest

pytestmark = pytest.mark.integration


def test_run_and_read(db):
    db.run("CREATE (:T {uid:'x'})")
    assert db.run_read("MATCH (n:T) RETURN n.uid AS uid") == [{"uid": "x"}]
