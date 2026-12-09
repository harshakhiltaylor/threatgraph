import json

import pytest

from src.eval.run import run_eval

pytestmark = pytest.mark.integration


@pytest.fixture
def eval_settings(db_settings, tmp_path):
    return db_settings.model_copy(update={"data_dir": tmp_path / "data"})


def test_run_eval_writes_summary(tmp_path, eval_settings, small_graph_service):
    d = run_eval(
        eval_settings,
        systems=["closed_book", "full"],
        suites=["qa"],
        limit=5,
        out_dir=tmp_path,
        service=small_graph_service,
        fake=True,
    )
    s = (d / "summary.md").read_text()
    assert "| full |" in s and "| closed_book |" in s
    assert "template" in s and "org_specific" in s and "post_cutoff" in s
    assert "Total LLM seconds" in s
    assert d.parent == tmp_path and (d / "results.jsonl").exists()
    rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    assert rows and {r["suite"] for r in rows} == {"qa"}
    assert {r["system"] for r in rows} == {"closed_book", "full"}
    assert len({r["item_id"] for r in rows}) <= 5


def test_run_eval_all_suites_fake(tmp_path, eval_settings, small_graph_service):
    d = run_eval(
        eval_settings,
        systems=["closed_book", "vector_rag", "t2c_only", "full"],
        suites=["extraction", "er", "qa", "global"],
        limit=3,
        out_dir=tmp_path,
        service=small_graph_service,
        fake=True,
    )
    s = (d / "summary.md").read_text()
    for name in ("closed_book", "vector_rag", "t2c_only", "full"):
        assert f"| {name} |" in s
    rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    assert {r["suite"] for r in rows} >= {"extraction", "er", "qa", "global"}
    assert all(r["suite"] != "qa" or r["qtype"] != "GLOBAL" for r in rows)
    glob = [r for r in rows if r["suite"] == "global"]
    assert glob and all(0.0 <= v <= 1.0 for v in glob[0]["win_rates"].values())


def test_extraction_missing_row(tmp_path, eval_settings, small_graph_service):
    d = run_eval(
        eval_settings,
        systems=["full"],
        suites=["extraction"],
        out_dir=tmp_path,
        service=small_graph_service,
        fake=True,
    )
    assert "missing" in (d / "summary.md").read_text()
    rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    assert rows == [{"suite": "extraction", "system": "extractor", "status": "missing"}]


def test_extraction_reads_file(tmp_path, eval_settings, small_graph_service):
    p = eval_settings.data_dir / "processed"
    p.mkdir(parents=True)
    micro = {"precision": 0.5, "recall": 0.25, "f1": 0.33, "recall_nonliteral": None}
    (p / "extraction_eval.json").write_text(
        json.dumps(
            {
                "docs_evaluated": 2,
                "micro": {"combined": micro, "llm_only": micro, "regex_only": micro},
            }
        )
    )
    d = run_eval(
        eval_settings,
        systems=["full"],
        suites=["extraction"],
        out_dir=tmp_path,
        service=small_graph_service,
        fake=True,
    )
    s = (d / "summary.md").read_text()
    assert "combined" in s and "0.500" in s and "missing" not in s


def test_er_suite_on_small_graph(tmp_path, eval_settings, small_graph_service):
    d = run_eval(
        eval_settings,
        systems=["full"],
        suites=["er"],
        out_dir=tmp_path,
        service=small_graph_service,
        fake=True,
    )
    rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    assert len(rows) >= 1 and all(r["suite"] == "er" for r in rows)
    assert {r["gold_uid"] for r in rows} <= {"G0001", "G0002"}
    assert all(r["alias"] in ("Cozy Bear", "Carbon Spider") for r in rows)
    s = (d / "summary.md").read_text()
    assert "accuracy" in s.lower() and "leak" in s
    # exact values on small_graph: one held-out alias, unresolvable without vector/LLM steps
    assert len(rows) == 1 and rows[0]["correct"] is False and rows[0]["method"] == "new"
    assert "| 1 | 0 | 0.000 | new=1 |" in s


def test_er_index_lacks_holdout_and_no_vector_or_llm(
    db, small_graph, small_graph_service, monkeypatch
):
    from src.eval.run import _er_resolver

    class Boom:
        def __getattr__(self, name):
            if name == "close":  # fixture teardown
                return lambda: None
            raise AssertionError(f"vector/LLM step used: {name}")

    svc = small_graph_service
    monkeypatch.setattr(svc, "embedder", Boom())
    monkeypatch.setattr(svc, "llm", Boom())
    holdout, resolver = _er_resolver(svc, db)
    assert holdout and resolver.use_vector is False
    for alias, uid in holdout:
        assert resolver.index.lookup("ThreatActor", alias) == set()
        assert resolver.index.has("ThreatActor", uid)
        resolver.resolve(alias, "ThreatActor")  # must not touch embedder or llm


def test_run_eval_isolates_failing_item(
    tmp_path, eval_settings, small_graph_service, monkeypatch
):
    from src.eval.baselines import FullSystem

    orig = FullSystem.run
    calls = {"n": 0}

    def flaky(self, q):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("kaboom")
        return orig(self, q)

    monkeypatch.setattr(FullSystem, "run", flaky)
    d = run_eval(
        eval_settings,
        systems=["full"],
        suites=["qa"],
        limit=4,
        out_dir=tmp_path,
        service=small_graph_service,
        fake=True,
    )
    rows = [json.loads(line) for line in (d / "results.jsonl").read_text().splitlines()]
    errs = [r for r in rows if r["status"] == "error"]
    assert len(rows) == 4 and len(errs) == 1 and errs[0]["error"] == "kaboom"
    assert "| full | 3 | 1 |" in (d / "summary.md").read_text()


def test_run_eval_rejects_unknown_names(tmp_path, eval_settings):
    with pytest.raises(ValueError, match="bogus"):
        run_eval(eval_settings, systems=["bogus"], suites=["qa"], out_dir=tmp_path)
    with pytest.raises(ValueError, match="nope"):
        run_eval(eval_settings, systems=["full"], suites=["nope"], out_dir=tmp_path)
