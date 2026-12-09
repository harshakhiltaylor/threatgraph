import json

import pytest
from typer.testing import CliRunner

from src import cli
from src.answer.generate import ABSTAIN_TEXT
from src.embed import HashEmbedder, OverlapReranker
from src.llm import FakeLLM
from src.retrieve.router import RetrievalResult
from src.service import AskResult, ThreatGraphService

pytestmark = pytest.mark.integration


def test_service_end_to_end_fake(small_graph_service):
    r = small_graph_service.ask("Are we exposed?")
    assert isinstance(r, AskResult)
    assert not r.answer.abstained and r.retrieval.route == "EXPOSURE"
    assert r.answer.citations and r.elapsed_ms >= 0 and r.llm_seconds >= 0


def test_service_error_route_abstains(small_graph_service, monkeypatch):
    from src.retrieve.context import Context
    from src.retrieve.query_analysis import QType, QueryAnalysis

    bad = RetrievalResult(
        QueryAnalysis(question="q", qtype=QType.OUT_OF_SCOPE, router_failed=True),
        Context([], True, ["analysis failed"]),
        "ERROR",
        ["route=ERROR"],
        set(),
        set(),
        0,
    )
    monkeypatch.setattr(small_graph_service.retriever, "retrieve", lambda q: bad)
    r = small_graph_service.ask("q")
    assert r.answer.abstained and "analysis failed" in r.answer.text
    assert r.navigator is None
    assert small_graph_service.llm.calls == [] or all(
        c["role"] != "answer" for c in small_graph_service.llm.calls
    )


def test_service_navigator_for_techniques(small_graph_service):
    r = small_graph_service.ask("Are we exposed?")
    assert r.retrieval.technique_uids
    ids = [t["techniqueID"] for t in r.navigator["techniques"]]
    assert ids and ids == sorted(set(ids)) and set(ids) == r.retrieval.technique_uids
    assert (
        r.navigator["versions"]["attack"]
        == small_graph_service.settings.attack_version.split(".")[0]
    )


def test_service_navigator_none_without_techniques(small_graph_service, monkeypatch):
    real = small_graph_service.retriever.retrieve

    def no_tech(q):
        res = real(q)
        res.technique_uids = set()
        return res

    monkeypatch.setattr(small_graph_service.retriever, "retrieve", no_tech)
    assert small_graph_service.ask("Are we exposed?").navigator is None


def test_cloud_model_refused(db_settings, db):
    s = db_settings.model_copy(update={"answer_model": "glm-4.6:cloud"})
    with pytest.raises(RuntimeError, match="cloud"):
        ThreatGraphService(s, fake=True, db=db)


def test_injectable_and_context_manager(db_settings, small_graph):
    from src.db import GraphDB

    d = GraphDB.from_settings(db_settings)
    llm = FakeLLM({"answer": "x [F1]"})
    with ThreatGraphService(
        db_settings,
        db=d,
        llm=llm,
        embedder=HashEmbedder(32),
        reranker=OverlapReranker(),
    ) as svc:
        assert svc.llm is llm


def test_cli_ask_json(db_settings, small_graph, tmp_path, monkeypatch):
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(cli.app, ["ask", "Are we exposed?", "--json", "--fake"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout[res.stdout.index("{") :])
    assert out["route"] == "EXPOSURE"
    for k in (
        "text",
        "citations",
        "abstained",
        "invalid_citations",
        "model",
        "trace",
        "subgraph_uids",
        "technique_uids",
        "navigator",
        "llm_seconds",
        "elapsed_ms",
    ):
        assert k in out
    assert out["subgraph_uids"] == sorted(out["subgraph_uids"])
    assert out["abstained"] is False and out["text"] != ABSTAIN_TEXT


def test_cli_ask_plain_show_context(small_graph, db_settings, tmp_path, monkeypatch):
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(
        cli.app, ["ask", "Are we exposed?", "--fake", "--show-context"]
    )
    assert res.exit_code == 0, res.output
    assert "<graph>" in res.output and "## Graph facts" in res.output
    assert "route: EXPOSURE" in res.output


def test_cli_json_show_context_and_navigator_files(
    small_graph, db_settings, tmp_path, monkeypatch
):
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(
        cli.app, ["ask", "Are we exposed?", "--fake", "--json", "--show-context"]
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout[res.stdout.index("{") :])
    assert "## Graph facts" in out["context"]
    proc = tmp_path / "data" / "processed"
    # fake mode must not touch navigator_last.json
    assert not (proc / "navigator_last.json").exists()
    fake_path = proc / "navigator_fake.json"
    assert fake_path.exists() and json.loads(fake_path.read_text())["techniques"]
    assert out["navigator_path"] == str(fake_path)


def test_cli_writes_navigator_last_when_real(
    small_graph, db_settings, tmp_path, monkeypatch
):
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    import src.service as service_mod

    real_cls = service_mod.ThreatGraphService

    def fake_cls(settings, *, fake=False, **kw):
        return real_cls(settings, fake=True, **kw)

    monkeypatch.setattr(service_mod, "ThreatGraphService", fake_cls)
    res = CliRunner().invoke(cli.app, ["ask", "Are we exposed?"])
    assert res.exit_code == 0, res.output
    path = tmp_path / "data" / "processed" / "navigator_last.json"
    assert (
        path.exists() and json.loads(path.read_text())["domain"] == "enterprise-attack"
    )
    assert str(path) in res.output.replace("\n", "")


def test_injected_db_and_llm_stay_open_after_close(db_settings, small_graph):
    from src.db import GraphDB

    d = GraphDB.from_settings(db_settings)
    llm = FakeLLM({"answer": "x [F1]"})
    closed = []
    llm.close = lambda: closed.append(1)
    svc = ThreatGraphService(
        db_settings,
        db=d,
        llm=llm,
        embedder=HashEmbedder(32),
        reranker=OverlapReranker(),
    )
    svc.close()
    assert closed == []
    assert d.run("RETURN 1 AS x") == [{"x": 1}]
    d.close()


def test_constructor_failure_closes_owned_db(db_settings, small_graph, monkeypatch):
    import src.service as service_mod

    closed = []
    real_close = service_mod.GraphDB.close
    monkeypatch.setattr(
        service_mod.GraphDB, "close", lambda self: (closed.append(1), real_close(self))
    )

    def boom(db):
        raise ValueError("boom")

    monkeypatch.setattr(service_mod.AliasIndex, "from_db", staticmethod(boom))
    with pytest.raises(ValueError, match="boom"):
        ThreatGraphService(db_settings, fake=True)
    assert closed == [1]


@pytest.mark.parametrize("field", ["embed_model", "rerank_model", "judge_model"])
def test_cloud_refused_for_every_model_field(db_settings, db, field):
    s = db_settings.model_copy(update={field: "x:cloud"})
    with pytest.raises(RuntimeError, match=field):
        ThreatGraphService(s, fake=True, db=db)


def test_service_corrects_wrong_name_for_id(small_graph, db_settings):
    def respond(system, user, schema):
        if schema is not None:
            from src.llm import LLMFailure

            return LLMFailure("invalid_json", "no structured output")
        return "G0001 (Totally Wrong/SUNBURST) uses T1190 (Exploitation for Privilege Escalation) [F1]."

    with ThreatGraphService(
        db_settings,
        llm=FakeLLM(respond),
        embedder=HashEmbedder(32),
        reranker=OverlapReranker(),
    ) as svc:
        r = svc.ask("What is G0001?")
    ctx = r.retrieval.context
    assert ctx.names["G0001"][0] == "APT29"
    assert "G0001 (APT29)" in r.answer.text
    assert "T1190 (Exploit Public-Facing Application)" in r.answer.text
    assert len(r.answer.name_fixes) == 2
