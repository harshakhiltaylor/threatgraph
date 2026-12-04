import os
from pathlib import Path

import pytest

from src.config import Settings
from src.db import GraphDB

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_paths() -> dict[str, Path]:
    """Offline source files for ``run_ingest``, keyed like ``download.SOURCES`` plus
    ``cve`` (a directory holding ``cve_<CVE-ID>.json`` records) and ``epss``."""
    return {
        "attack": FIXTURES / "attack_mini.json",
        "misp_actors": FIXTURES / "misp_actors_mini.json",
        "kev": FIXTURES / "kev_mini.json",
        "cve": FIXTURES,
        "cwe": FIXTURES / "cwe_mini.xml",
        "capec": FIXTURES / "capec_mini.xml",
        "ctid_kev": FIXTURES / "ctid_kev_mini.json",
        "epss": FIXTURES / "epss_mini.json",
    }


@pytest.fixture(scope="session")
def _neo4j_container():
    from testcontainers.community.neo4j import Neo4jContainer

    container = (
        Neo4jContainer("neo4j:5.26-community")
        .with_env("NEO4J_PLUGINS", '["graph-data-science"]')
        .with_env("NEO4J_dbms_security_procedures_unrestricted", "gds.*")
    )
    with container as c:
        yield c


@pytest.fixture(scope="session")
def _neo4j_creds(_neo4j_container):
    c = _neo4j_container
    return c.get_connection_url(), c.username, c.password


@pytest.fixture
def db(_neo4j_creds):
    database = GraphDB(*_neo4j_creds)
    _wipe(database)
    yield database
    database.close()


def _wipe(database: GraphDB) -> None:
    database.run("MATCH (n) DETACH DELETE n")
    for row in database.run("SHOW CONSTRAINTS YIELD name RETURN name"):
        database.run(f"DROP CONSTRAINT `{row['name']}` IF EXISTS")
    for row in database.run("SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name"):
        database.run(f"DROP INDEX `{row['name']}` IF EXISTS")


def _clean_tg_env(monkeypatch) -> None:
    for k in list(os.environ):
        if k.startswith("TG_"):
            monkeypatch.delenv(k)


@pytest.fixture
def settings(monkeypatch):
    _clean_tg_env(monkeypatch)
    return Settings(_env_file=None, neo4j_password="pw")


@pytest.fixture
def tmp_settings(monkeypatch, tmp_path):
    _clean_tg_env(monkeypatch)
    return Settings(_env_file=None, neo4j_password="pw", data_dir=tmp_path / "data")


@pytest.fixture
def db_settings(monkeypatch, _neo4j_creds):
    _clean_tg_env(monkeypatch)
    uri, user, password = _neo4j_creds
    return Settings(_env_file=None, neo4j_uri=uri, neo4j_user=user, neo4j_password=password)


@pytest.fixture
def chunk_fixture():
    from src.corpus.chunk import Chunk

    text = (
        "[AA00-000A] Initial access\n"
        "APT29 exploited CVE-2023-42793 in JetBrains TeamCity to gain initial access. "
        "The actor then used PowerShell to download additional tooling."
    )
    return Chunk(
        uid="doc:AA00-000A#0",
        doc_uid="doc:AA00-000A",
        position=0,
        heading="Initial access",
        text=text,
        token_count=len(text) // 4,
    )


@pytest.fixture
def make_fake_llm():
    """Factory: ``make_fake_llm([r1, r2, ...])`` -> FakeLLM answering call i with ``rs[i]``
    (last response repeats; an Exception is raised). ``make_fake_llm(callable)`` passes through."""
    from src.llm import FakeLLM

    def build(responses):
        if callable(responses) or isinstance(responses, dict):
            return FakeLLM(responses)
        seq = list(responses)
        state = {"i": 0}

        def respond(system, user, schema):
            i = min(state["i"], len(seq) - 1)
            state["i"] += 1
            return seq[i]

        return FakeLLM(respond)

    return build
