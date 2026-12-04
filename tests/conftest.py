import os

import pytest

from src.config import Settings
from src.db import GraphDB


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
