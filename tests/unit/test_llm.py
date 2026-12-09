import json

import httpx
import pytest
from pydantic import BaseModel

from src.llm import (
    FakeLLM,
    LLMFailure,
    LLMItem,
    OllamaLLM,
    UsageTracker,
    ensure_model,
)

URL = "http://localhost:11434/api/chat"


class Out(BaseModel):
    x: int


def ok(content):
    return {
        "message": {"content": content},
        "prompt_eval_count": 100,
        "eval_count": 10,
        "done": True,
    }


def test_structured_caches(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).respond(json=ok('{"x": 1}'))
    llm = OllamaLLM(settings, tmp_path / "c.sqlite")
    assert llm.structured(system="s", user="u", schema=Out, role="extract") == Out(x=1)
    assert llm.structured(system="s", user="u", schema=Out, role="extract") == Out(x=1)
    assert route.call_count == 1 and llm.tracker.cache_hits == 1
    body = json.loads(route.calls[0].request.content)
    assert body["model"] == "qwen3.5:9b" and body["format"]["properties"]["x"]
    assert body["options"]["temperature"] == 0 and body["think"] is False
    assert body["stream"] is False and body["keep_alive"] == "30m"
    assert (
        body["options"]["num_ctx"] == settings.llm_num_ctx
        and body["options"]["num_predict"] == 4096
    )


def test_cache_persists_and_creates_parent(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).respond(json=ok('{"x": 1}'))
    p = tmp_path / "a" / "b" / "c.sqlite"
    OllamaLLM(settings, p).structured(system="s", user="u", schema=Out, role="extract")
    OllamaLLM(settings, p).structured(system="s", user="u", schema=Out, role="extract")
    assert route.call_count == 1


def test_tracker_counts_tokens(tmp_path, respx_mock, settings):
    respx_mock.post(URL).respond(json=ok('{"x": 1}'))
    llm = OllamaLLM(settings, tmp_path / "c.sqlite")
    llm.structured(system="s", user="u", schema=Out, role="extract")
    t = llm.tracker
    assert (t.calls, t.prompt_tokens, t.completion_tokens) == (1, 100, 10)
    assert t.seconds >= 0


def test_text_returns_content(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).respond(json=ok("hello"))
    llm = OllamaLLM(settings, tmp_path / "c.sqlite")
    assert llm.text(system="s", user="u", role="answer", max_tokens=50) == "hello"
    body = json.loads(route.calls[0].request.content)
    assert "format" not in body and body["options"]["num_predict"] == 50


def test_invalid_json_retries_then_fails(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).respond(json=ok('{"x": "not-int"'))
    with pytest.raises(LLMFailure) as e:
        OllamaLLM(settings, tmp_path / "c.sqlite").structured(
            system="s", user="u", schema=Out, role="extract"
        )
    assert e.value.reason == "invalid_json" and route.call_count == 2


def test_invalid_json_repaired_on_retry(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).mock(
        side_effect=[
            httpx.Response(200, json=ok("oops")),
            httpx.Response(200, json=ok('{"x": 2}')),
        ]
    )
    llm = OllamaLLM(settings, tmp_path / "c.sqlite")
    assert llm.structured(system="s", user="u", schema=Out, role="extract").x == 2
    msgs = json.loads(route.calls[1].request.content)["messages"]
    assert (
        msgs[-2] == {"role": "assistant", "content": "oops"}
        and msgs[-1]["role"] == "user"
    )


def test_failures_not_cached(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).respond(json=ok("bad"))
    llm = OllamaLLM(settings, tmp_path / "c.sqlite")
    for _ in range(2):
        with pytest.raises(LLMFailure):
            llm.structured(system="s", user="u", schema=Out, role="extract")
    assert route.call_count == 4


def test_timeout_retries_then_fails(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).mock(side_effect=httpx.ReadTimeout("t"))
    with pytest.raises(LLMFailure) as e:
        OllamaLLM(settings, tmp_path / "c.sqlite").text(
            system="s", user="u", role="answer"
        )
    assert e.value.reason == "timeout" and route.call_count == 2


def test_connection_error_is_timeout(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(LLMFailure) as e:
        OllamaLLM(settings, tmp_path / "c.sqlite").text(
            system="s", user="u", role="answer"
        )
    assert e.value.reason == "timeout" and route.call_count == 2


def test_http_400_think_retried_without_think(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).mock(
        side_effect=[
            httpx.Response(400, json={"error": '"m" does not support think'}),
            httpx.Response(200, json=ok('{"x": 3}')),
        ]
    )
    llm = OllamaLLM(settings, tmp_path / "c.sqlite")
    assert llm.structured(system="s", user="u", schema=Out, role="extract").x == 3
    assert route.call_count == 2
    assert "think" in json.loads(route.calls[0].request.content)
    assert "think" not in json.loads(route.calls[1].request.content)


@pytest.mark.parametrize(
    "status,body",
    [(400, {"error": "bad"}), (404, {"error": "think"}), (500, {"error": "boom"})],
)
def test_http_error(tmp_path, respx_mock, settings, status, body):
    route = respx_mock.post(URL).respond(status, json=body)
    with pytest.raises(LLMFailure) as e:
        OllamaLLM(settings, tmp_path / "c.sqlite").text(
            system="s", user="u", role="answer"
        )
    assert e.value.reason == "http_error" and route.call_count == 1


def test_map_structured_isolates_failures(tmp_path, respx_mock, settings):
    respx_mock.post(URL).mock(
        side_effect=lambda req: httpx.Response(
            200, json=ok('{"x": 1}' if b"u1" in req.content else "bad")
        )
    )
    res = OllamaLLM(settings, tmp_path / "c.sqlite").map_structured(
        [LLMItem("a", "s", "u1"), LLMItem("b", "s", "u2")], schema=Out, role="extract"
    )
    assert isinstance(res["a"], Out) and isinstance(res["b"], LLMFailure)


def test_map_structured_threaded(tmp_path, respx_mock, settings):
    respx_mock.post(URL).respond(json=ok('{"x": 1}'))
    s = settings.model_copy(update={"llm_workers": 4})
    items = [LLMItem(str(i), "s", f"u{i}") for i in range(8)]
    llm = OllamaLLM(s, tmp_path / "c.sqlite")
    res = llm.map_structured(items, schema=Out, role="extract")
    assert len(res) == 8 and all(r == Out(x=1) for r in res.values())
    assert llm.tracker.calls == 8


def test_ensure_model_missing(respx_mock, settings):
    respx_mock.get("http://localhost:11434/api/tags").respond(
        json={"models": [{"name": "other:1b"}]}
    )
    with pytest.raises(RuntimeError, match="ollama pull qwen3.5:9b"):
        ensure_model(settings)


def test_ensure_model_present(respx_mock, settings):
    respx_mock.get("http://localhost:11434/api/tags").respond(
        json={"models": [{"name": "qwen3.5:9b"}]}
    )
    ensure_model(settings)


def test_fake_llm_records_and_raises():
    fake = FakeLLM({"Out": Out(x=5), "answer": "hi", "router": LLMFailure("timeout")})
    assert fake.structured(system="s", user="u", schema=Out, role="extract") == Out(x=5)
    assert fake.text(system="s2", user="u2", role="answer") == "hi"
    with pytest.raises(LLMFailure):
        fake.text(system="s", user="u", role="router")
    assert fake.calls[0] == {
        "system": "s",
        "user": "u",
        "schema": Out,
        "role": "extract",
    }
    assert len(fake.calls) == 3 and fake.tracker.calls == 3


def test_fake_llm_callable_map():
    def resp(system, user, schema):
        return ValueError("boom") if user == "bad" else Out(x=int(user))

    fake = FakeLLM(resp)
    res = fake.map_structured(
        [LLMItem("a", "s", "1"), LLMItem("b", "s", "bad")], schema=Out, role="extract"
    )
    assert res["a"] == Out(x=1) and isinstance(res["b"], LLMFailure)


def test_usage_tracker_add():
    t = UsageTracker()
    t.add("extract", 5, 2, 1.5)
    t.add("answer", 1, 1, 0.5)
    assert (t.prompt_tokens, t.completion_tokens, t.seconds, t.calls) == (6, 3, 2.0, 2)


def test_think_downgrade_is_per_model(tmp_path, respx_mock, settings):
    s = settings.model_copy(update={"router_model": "plain:1b"})
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append((body["model"], "think" in body))
        if body["model"] == "plain:1b" and "think" in body:
            return httpx.Response(400, json={"error": "does not support think"})
        return httpx.Response(200, json=ok('{"x": 1}'))

    respx_mock.post(URL).mock(side_effect=handler)
    llm = OllamaLLM(s, tmp_path / "c.sqlite")
    llm.structured(system="s", user="u", schema=Out, role="router")
    llm.structured(system="s", user="u2", schema=Out, role="extract")
    assert seen == [("plain:1b", True), ("plain:1b", False), ("qwen3.5:9b", True)]


def test_retry_budget_pinned_validation_then_timeouts(tmp_path, respx_mock, settings):
    route = respx_mock.post(URL).mock(
        side_effect=[
            httpx.Response(200, json=ok("bad")),
            httpx.ReadTimeout("t"),
            httpx.ReadTimeout("t"),
        ]
    )
    with pytest.raises(LLMFailure) as e:
        OllamaLLM(settings, tmp_path / "c.sqlite").structured(
            system="s", user="u", schema=Out, role="extract"
        )
    assert e.value.reason == "timeout" and route.call_count == 3
