import pytest
from pydantic import BaseModel

from src.config import Settings
from src.llm import OllamaLLM, ensure_model

pytestmark = pytest.mark.live


class Answer(BaseModel):
    capital: str


def test_structured_live(tmp_path):
    settings = Settings(_env_file=None, neo4j_password="pw")
    ensure_model(settings)
    llm = OllamaLLM(settings, tmp_path / "c.sqlite")
    out = llm.structured(
        system="Answer with JSON.",
        user="What is the capital of France?",
        schema=Answer,
        role="answer",
        max_tokens=256,
    )
    assert "paris" in out.capital.lower()
    assert llm.tracker.calls == 1 and llm.tracker.completion_tokens > 0
