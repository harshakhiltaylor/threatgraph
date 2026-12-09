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
    for row in database.run(
        "SHOW INDEXES YIELD name, type WHERE type <> 'LOOKUP' RETURN name"
    ):
        database.run(f"DROP INDEX `{row['name']}` IF EXISTS")


def _cypher_statements(path: Path) -> list[str]:
    """Statements of a fixture ``.cypher`` file: full-line ``//`` comments dropped, split on
    ``;`` at line ends."""
    body = "\n".join(
        line
        for line in path.read_text().splitlines()
        if not line.lstrip().startswith("//")
    )
    return [s.strip() for s in body.split(";\n") if s.strip().rstrip(";").strip()]


@pytest.fixture
def small_graph(db):
    """``tests/fixtures/graph_small.cypher`` loaded on a fresh schema (dim 32) with
    ``HashEmbedder(32)`` embeddings on every vector label. Shared by Tasks 21, 22, 26+.

    The ``tg_ppr`` GDS projection is dropped in setup (the db wipe leaves GDS graphs
    alone) and again in teardown."""
    from types import SimpleNamespace

    from src.embed import HashEmbedder
    from src.graph.embeddings import embed_nodes
    from src.graph.projections import drop_projection
    from src.schema import VECTOR_LABELS, apply_schema

    drop_projection(db)
    apply_schema(db, 32)
    for stmt in _cypher_statements(FIXTURES / "graph_small.cypher"):
        db.run(stmt.rstrip(";"))
    embed_nodes(db, HashEmbedder(32), list(VECTOR_LABELS))
    yield SimpleNamespace(
        actor="G0001",  # APT29 / Cozy Bear
        actor2="G0002",  # FIN7
        actors=["G0001", "G0002"],
        cve="CVE-2024-3400",  # KEV, ransomware, EXPLOITS from G0001 (authoritative)
        cves=["CVE-2024-3400", "CVE-2023-42793", "CVE-2024-0012"],
        weakness="CWE-77",
        techniques=["T1190", "T1133", "T1078", "T1059.001", "T1566.001", "T1486"],
        products=["cpe:paloaltonetworks:pan-os", "cpe:jetbrains:teamcity"],
        assets=["asset:fw-01", "asset:fw-02", "asset:build-01"],
        mitigations=["M1026", "M1030", "M1032", "M1038", "M1042", "M1050"],
        detection_strategies=["DET0001", "DET0002"],
        analytics=["AN0001", "AN0002"],
        document="doc:AA24-193A",
        chunks=["doc:AA24-193A#0", "doc:AA24-193A#1"],
        community="c:0:1",
    )
    drop_projection(db)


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
    return Settings(
        _env_file=None, neo4j_uri=uri, neo4j_user=user, neo4j_password=password
    )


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


@pytest.fixture
def small_graph_service(small_graph, db_settings):
    """``ThreatGraphService(fake=True)`` over the small graph in the test container
    (FakeLLM, HashEmbedder(32), OverlapReranker). Shared with Task 27 (``run_eval``)."""
    from src.service import ThreatGraphService

    svc = ThreatGraphService(db_settings, fake=True)
    yield svc
    svc.close()


@pytest.fixture
def small_graph_with_llm_edge(db, small_graph):
    """small_graph plus LLM-only (non-authoritative or flagless) edges that yield T1999."""
    db.run(
        "CREATE (:Technique {uid: 'T1999', name: 'LLM Only Technique', is_subtechnique: false})"
    )
    db.run(
        "MATCH (a:ThreatActor {uid:'G0001'}), (m:Mitigation {uid:'M1050'}), "
        "(v:Vulnerability {uid:'CVE-2024-3400'}), (t:Technique {uid:'T1999'}) "
        "CREATE (a)-[:USES {sources:['llm'], authoritative:false}]->(t), "
        "(m)-[:MITIGATES {sources:['llm'], authoritative:false}]->(t), "
        "(v)-[:ENABLES {sources:['llm']}]->(t)"
    )
    return small_graph
