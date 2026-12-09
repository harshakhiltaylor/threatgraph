import csv
import json

import httpx
import pycountry
import pytest
from typer.testing import CliRunner

from src.graphmodel import SECTORS
from src.ingest.pipeline import offline_paths_from_dir, run_ingest

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("offline ingest must not touch the network")

    monkeypatch.setattr(httpx.Client, "send", boom)


def _totals(db):
    return (
        db.run("MATCH (n) RETURN count(n) AS c")[0]["c"],
        db.run("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"],
    )


def test_ingest_offline(db, tmp_settings, fixture_paths):
    run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    rows = db.run("""MATCH (a:Asset)-[:RUNS]->(p:Product)<-[:AFFECTS]-(v:Vulnerability {in_kev:true})
                     RETURN count(*) AS n""")
    assert rows[0]["n"] >= 1
    before = _totals(db)
    run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    assert _totals(db) == before  # re-run is idempotent


def test_sectors_and_countries_seeded(db, tmp_settings, fixture_paths):
    run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    sectors = {
        r["u"]: r["n"]
        for r in db.run("MATCH (s:Sector) RETURN s.uid AS u, s.name AS n")
    }
    assert sectors == {f"sector:{k}": v for k, v in SECTORS.items()}
    n_countries = db.run("MATCH (c:Country) RETURN count(c) AS c")[0]["c"]
    assert n_countries == len(pycountry.countries)
    assert (
        db.run("MATCH (c:Country {uid:'country:FR'}) RETURN c.name AS n")[0]["n"]
        == "France"
    )


def test_two_phase_load_keeps_cross_stage_edges(db, tmp_settings, fixture_paths):
    counts = run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    # CWE is parsed before CAPEC creates CAPEC-88: only a two-phase load keeps this edge.
    q = (
        "MATCH (:Weakness {uid:'CWE-77'})-[r:EXPLOITED_BY_PATTERN]->(:AttackPattern {uid:'CAPEC-88'})"
        " RETURN r.sources AS s"
    )
    assert db.run(q)[0]["s"] == ["cwe"]
    assert (
        db.run(
            "MATCH (:AttackPattern {uid:'CAPEC-88'})-[r:MAPS_TO]->(:Technique {uid:'T1190'}) RETURN count(r) AS c"
        )[0]["c"]
        == 1
    )
    assert (
        db.run(
            "MATCH (:Vulnerability {uid:'CVE-2024-3400'})-[r:ENABLES]->(:Technique {uid:'T1190'})"
            " RETURN r.mapping_type AS m"
        )[0]["m"]
        == "exploitation_technique"
    )
    # counts report edges actually written: the other CTID rows target CVEs not in the graph
    assert (
        counts["ENABLES"]
        == db.run("MATCH ()-[r:ENABLES]->() RETURN count(r) AS c")[0]["c"]
        == 1
    )
    assert counts["EXPLOITED_BY_PATTERN"] == 1  # CAPEC-136 is not in the CAPEC fixture
    assert counts["Sector"] == len(SECTORS)


def test_kev_products_resolved_and_merged(db, tmp_settings, fixture_paths):
    run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    r = db.run(
        "MATCH (:Vulnerability {uid:'CVE-2024-3400'})-[r:AFFECTS]->(p:Product)"
        " RETURN p.uid AS p, r.sources AS s, r.support_count AS c, r.versions AS v, p.aliases AS a"
    )
    assert len(r) == 1
    assert r[0]["p"] == "cpe:paloaltonetworks:pan-os"
    assert sorted(r[0]["s"]) == ["cvelist", "kev"]
    assert r[0]["c"] == 2
    assert r[0]["v"] == ["10.2.0", "11.0.0", "11.1.0"]
    assert r[0]["a"]  # KEV display string folded into the CPE product
    assert not db.run(
        "MATCH (p:Product) WHERE p.uid STARTS WITH 'kev:' AND p.uid ENDS WITH ':pan-os' RETURN p"
    )


def test_epss_only_scores_known_vulnerabilities(db, tmp_settings, fixture_paths):
    run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    assert (
        db.run("MATCH (v:Vulnerability {uid:'CVE-2024-3400'}) RETURN v.epss AS e")[0][
            "e"
        ]
        == 0.99999
    )
    assert not db.run("MATCH (v:Vulnerability {uid:'CVE-2021-44228'}) RETURN v")


def test_inventory_written(db, tmp_settings, fixture_paths):
    run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    assert (
        db.run("MATCH (a:Asset) WHERE a.synthetic = true RETURN count(a) AS c")[0]["c"]
        == 60
    )
    assert db.run("MATCH ()-[r:RUNS]->() RETURN count(r) AS c")[0]["c"] == 60
    path = tmp_settings.data_dir / "processed" / "inventory.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60 and {"hostname", "product_uid", "version"} <= set(rows[0])
    revoked = json.loads(
        (tmp_settings.data_dir / "processed" / "attack_revoked.json").read_text()
    )
    assert revoked == {"T1086": "T1059.001"}


def test_inventory_regenerated_when_products_change(
    db, tmp_settings, fixture_paths, tmp_path
):
    run_ingest(tmp_settings, db, offline_paths=fixture_paths)
    kev = json.loads(fixture_paths["kev"].read_text())
    for i in range(5):
        kev["vulnerabilities"].append(
            {
                "cveID": f"CVE-2099-000{i}",
                "vendorProject": f"Acme{i}",
                "product": f"Widget{i}",
            }
        )
    changed = tmp_path / "kev_changed.json"
    changed.write_text(json.dumps(kev))
    run_ingest(tmp_settings, db, offline_paths={**fixture_paths, "kev": changed})

    with (tmp_settings.data_dir / "processed" / "inventory.csv").open(newline="") as f:
        csv_pairs = sorted((r["hostname"], r["product_uid"]) for r in csv.DictReader(f))
    graph_pairs = sorted(
        (r["h"], r["p"])
        for r in db.run(
            "MATCH (a:Asset)-[:RUNS]->(p:Product) RETURN a.hostname AS h, p.uid AS p"
        )
    )
    assert len(csv_pairs) == 60
    assert graph_pairs == csv_pairs
    assert db.run("MATCH (a:Asset) RETURN count(a) AS c")[0]["c"] == 60


def test_revoked_capec_target_remapped(db, tmp_settings, fixture_paths):
    paths = {**fixture_paths, "capec": fixture_paths["cve"] / "capec_revoked.xml"}
    run_ingest(tmp_settings, db, offline_paths=paths)
    got = db.run(
        "MATCH (:AttackPattern {uid:'CAPEC-242'})-[r:MAPS_TO]->(t) RETURN t.uid AS t, r.sources AS s"
    )
    assert got == [{"t": "T1059.001", "s": ["capec"]}]
    assert not db.run("MATCH (t {uid:'T1086'}) RETURN t")


def test_offline_paths_from_dir(fixture_paths):
    assert offline_paths_from_dir(fixture_paths["cve"]) == fixture_paths


def test_cli_init_ingest_stats(db, db_settings, tmp_path, monkeypatch, fixture_paths):
    from src import cli

    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    runner = CliRunner()
    res = runner.invoke(cli.app, ["init-db"])
    assert res.exit_code == 0, res.output
    assert db.run("MATCH (s:Sector) RETURN count(s) AS c")[0]["c"] == len(SECTORS)
    res = runner.invoke(cli.app, ["ingest", "--offline-dir", str(fixture_paths["cve"])])
    assert res.exit_code == 0, res.output
    res = runner.invoke(cli.app, ["stats"])
    assert res.exit_code == 0, res.output
    assert "ThreatActor" in res.output and "RUNS" in res.output
