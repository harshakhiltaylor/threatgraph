import os

import pytest

from src.config import Settings


def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("TG_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("TG_NEO4J_PASSWORD", "pw")


def test_defaults(monkeypatch):
    _clean_env(monkeypatch)
    s = Settings(_env_file=None)
    assert s.model_for("extract") == "qwen3.5:9b"
    assert s.embed_dim == 1024
    assert s.attack_version == "20.1"
    assert (
        Settings(_env_file=None, answer_model="gemma4:12b").model_for("answer")
        == "gemma4:12b"
    )


def test_rejects_cloud_models(monkeypatch):
    _clean_env(monkeypatch)
    with pytest.raises(ValueError, match="zero-cost"):
        Settings(_env_file=None, llm_model="gpt-oss:20b-cloud")
    with pytest.raises(ValueError, match="zero-cost"):
        Settings(_env_file=None, judge_model="x-cloud")
