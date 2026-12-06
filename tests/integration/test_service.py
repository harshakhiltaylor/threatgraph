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
    r = small_graph_service.ask("Profile APT29")
    if r.retrieval.technique_uids:
        assert r.navigator and r.navigator["techniques"]
    else:
        assert r.navigator is None


def test_cloud_model_refused(db_settings, db):
    s = db_settings.model_copy(update={"answer_model": "glm-4.6:cloud"})
    with pytest.raises(RuntimeError, match="cloud"):
        ThreatGraphService(s, fake=True, db=db)


def test_injectable_and_context_manager(db_settings, small_graph):
    from src.db import GraphDB

    d = GraphDB.from_settings(db_settings)
    llm = FakeLLM({"answer": "x [F1]"})
    with ThreatGraphService(
        db_settings, db=d, llm=llm, embedder=HashEmbedder(32), reranker=OverlapReranker()
    ) as svc:
        assert svc.llm is llm


def test_cli_ask_json(small_graph_service, db_settings, small_graph, tmp_path, monkeypatch):
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(cli.app, ["ask", "Are we exposed?", "--json", "--fake"])
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout[res.stdout.index("{") :])
    assert out["route"] == "EXPOSURE"
    for k in ("text", "citations", "abstained", "invalid_citations", "model", "trace",
              "subgraph_uids", "technique_uids", "navigator", "llm_seconds", "elapsed_ms"):
        assert k in out
    assert out["subgraph_uids"] == sorted(out["subgraph_uids"])
    assert out["abstained"] is False and out["text"] != ABSTAIN_TEXT


def test_cli_ask_plain_show_context(small_graph, db_settings, tmp_path, monkeypatch):
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(cli.app, ["ask", "Are we exposed?", "--fake", "--show-context"])
    assert res.exit_code == 0, res.output
    assert "route" in res.output.lower() and "[F1]" in res.output or "[Q1]" in res.output
