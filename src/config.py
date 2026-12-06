from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Role = Literal["extract", "answer", "judge", "router"]


MODEL_FIELDS = (
    "llm_model",
    "extract_model",
    "answer_model",
    "judge_model",
    "router_model",
    "embed_model",
    "rerank_model",
)


def is_cloud_model(name: str | None) -> bool:
    return name is not None and "cloud" in name.lower()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="TG_", env_file=".env", extra="ignore"
    )

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str

    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen3.5:9b"
    extract_model: str | None = None
    answer_model: str | None = None
    judge_model: str | None = None
    router_model: str | None = None
    llm_num_ctx: int = 16384
    extract_max_tokens: int = 8192  # long chunks truncated mid-JSON at 4096
    llm_timeout_s: float = 600.0
    llm_workers: int = 1
    gleaning_passes: int = 0

    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    torch_device: str = "mps"

    attack_version: str = "20.1"
    data_dir: Path = Path("data")
    nvd_api_key: str | None = None
    max_advisories: int = 100

    context_budget_tokens: int = 12000
    min_rerank_score: float = 0.2

    @field_validator(*MODEL_FIELDS)
    @classmethod
    def _no_cloud_models(cls, v: str | None) -> str | None:
        if is_cloud_model(v):
            raise ValueError("cloud models are not allowed (zero-cost rule)")
        return v

    def model_for(self, role: Role) -> str:
        return getattr(self, f"{role}_model") or self.llm_model


@lru_cache
def get_settings() -> Settings:
    return Settings()
