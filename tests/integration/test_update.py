import json
import shutil

import pytest
from typer.testing import CliRunner

from src.embed import HashEmbedder
from src.graph.projections import ensure_ppr_projection, projection_exists
from src.update import UpdateStats, fake_update_llm, run_update

pytestmark = pytest.mark.integration

FIXTURES = __import__("pathlib").Path(__file__).parent.parent / "fixtures"
NEW_CVE = "CVE-2099-0001"
NEW_PRODUCT = "kev:acme:widget"


def _kev_entry(cve, vendor, product):
    return {
        "cveID": cve,
        "vendorProject": vendor,
        "product": product,
        "vulnerabilityName": f"{cve} name",
        "dateAdded": "2026-12-05",
        "shortDescription": "d",
        "requiredAction": "patch",
        "dueDate": "2026-12-20",
        "knownRansomwareCampaignUse": "Unknown",
        "cwes": [],
    }


@pytest.fixture
def update_env(db, small_graph, db_settings, tmp_path):
    """small_graph plus a 2-level community tree and an offline source set.

    c:0:1 (size 5, has Product kev:acme:widget as member) <- c:1:1 (parent);
    c:0:2 (size 3, untouched) <- c:1:2; c:0:3 is size 2 (below min_size)."""
    s = db_settings.model_copy(update={"data_dir": tmp_path / "data"})
    edge = (
        "{sources: ['derived'], authoritative: true, confidence: 1.0, support_count: 1}"
    )
    db.run("MATCH (c:Community {uid:'c:0:1'}) SET c.stale = false")
    db.run(f"CREATE (:Product {{uid: '{NEW_PRODUCT}', name: 'Acme Widget'}})")
    db.run(
        f"MATCH (m {{uid:'{NEW_PRODUCT}'}}), (c:Community {{uid:'c:0:1'}}) "
        f"CREATE (m)-[:IN_COMMUNITY {edge}]->(c)"
    )
    db.run(
        "CREATE (:Community {uid:'c:0:2', level:0, community_id:2, size:3, title:'old2', stale:false}),"
        " (:Community {uid:'c:0:3', level:0, community_id:3, size:2, title:'old3', stale:false}),"
        " (:Community {uid:'c:1:1', level:1, community_id:1, size:5, title:'old-p1', stale:false}),"
        " (:Community {uid:'c:1:2', level:1, community_id:2, size:3, title:'old-p2', stale:false})"
    )
    for parent, child in (("c:1:1", "c:0:1"), ("c:1:2", "c:0:2")):
        db.run(
            f"MATCH (p:Community {{uid:'{parent}'}}), (c:Community {{uid:'{child}'}}) "
            f"CREATE (p)-[:PARENT_OF {edge}]->(c)"
        )
    for uid, comm in (
        ("T1078", "c:0:2"),
        ("T1133", "c:0:2"),
        ("G0002", "c:0:2"),
        ("T1486", "c:0:3"),
        ("S0154", "c:0:3"),
    ):
        db.run(
            f"MATCH (m {{uid:'{uid}'}}), (c:Community {{uid:'{comm}'}}) "
            f"CREATE (m)-[:IN_COMMUNITY {edge}]->(c)"
        )
    src = tmp_path / "src"
    src.mkdir()
    kev = {
        "vulnerabilities": [
            _kev_entry("CVE-2024-3400", "Palo Alto Networks", "PAN-OS"),
            _kev_entry(NEW_CVE, "Acme", "Widget"),
        ]
    }
    (src / "kev.json").write_text(json.dumps(kev))
    shutil.copy(FIXTURES / "epss_mini.json", src / "epss.json")
    (src / "cves").mkdir()
    paths = {"kev": src / "kev.json", "epss": src / "epss.json", "cve": src / "cves"}
    return s, paths, tmp_path


def _titles(db):
    return {
        r["uid"]: (r["title"], r["stale"])
        for r in db.run(
            "MATCH (c:Community) RETURN c.uid AS uid, c.title AS title, c.stale AS stale"
        )
    }


def test_update_only_touches_new(db, update_env):
    s, paths, _ = update_env
    llm = fake_update_llm()
    st = run_update(s, db, llm, HashEmbedder(32), offline_paths=paths)
    assert isinstance(st, UpdateStats)
    assert st.new_kev == 1 and st.new_docs == 0
    assert st.stale_communities == 2  # c:0:1 and its parent c:1:1
    assert st.reports_regenerated == st.stale_communities
    again = run_update(s, db, llm, HashEmbedder(32), offline_paths=paths)
    assert (again.new_kev, again.new_docs, again.stale_communities) == (0, 0, 0)
    assert again.reports_regenerated == 0


def test_stale_propagates_to_ancestors_and_min_size_excluded(db, update_env):
    s, paths, _ = update_env
    st = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    t = _titles(db)
    # touched level-0 community and its parent regenerated and cleared
    assert t["c:0:1"][1] is False and t["c:1:1"] == ("Fake community report", False)
    assert st.stale_communities == st.reports_regenerated == 2
    # untouched branch left alone
    assert t["c:0:2"] == ("old2", False) and t["c:1:2"] == ("old-p2", False)


def test_below_min_size_not_counted_and_stays_stale(db, update_env):
    s, paths, _ = update_env
    db.run(
        "MATCH (m {uid:'kev:acme:widget'}), (c:Community {uid:'c:0:3'}) "
        "CREATE (m)-[:IN_COMMUNITY {sources:['derived']}]->(c)"
    )
    st = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    t = _titles(db)
    assert t["c:0:3"] == ("old3", True)  # marked stale, too small for a report
    assert st.stale_communities == st.reports_regenerated == 2


def test_update_never_runs_leiden(db, update_env, monkeypatch):
    from src import update
    from src.graph import communities

    def boom(*a, **k):
        raise AssertionError("Leiden must not run in tg update")

    monkeypatch.setattr(communities, "detect_communities", boom)
    assert not hasattr(update, "detect_communities")
    s, paths, _ = update_env
    before = db.run("MATCH (c:Community) RETURN count(c) AS n")[0]["n"]
    run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    assert db.run("MATCH (c:Community) RETURN count(c) AS n")[0]["n"] == before


def test_new_docs_only(db, update_env):
    s, paths, tmp = update_env
    adv = tmp / "advisories"
    adv.mkdir()
    shutil.copy(FIXTURES / "cisa_aa_sample.html", adv / "aa25-001a.html")
    p = {**paths, "advisories": adv}
    st = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=p)
    assert st.new_docs == 1
    assert (
        db.run("MATCH (d:Document {uid:'doc:AA25-001A'}) RETURN count(d) AS n")[0]["n"]
        == 1
    )
    assert (
        db.run(
            "MATCH (:Document {uid:'doc:AA25-001A'})-[:HAS_CHUNK]->(c) RETURN count(c) AS n"
        )[0]["n"]
        > 0
    )
    again = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=p)
    assert again.new_docs == 0 and again.new_kev == 0
    assert (
        db.run("MATCH (d:Document) RETURN count(d) AS n")[0]["n"] == 2
    )  # small_graph's + new


def test_no_advisories_key_never_discovers(db, update_env, monkeypatch):
    from src.corpus import cisa

    monkeypatch.setattr(
        cisa, "discover_advisories", lambda *a, **k: pytest.fail("network")
    )
    s, paths, _ = update_env
    assert (
        run_update(
            s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths
        ).new_docs
        == 0
    )


def test_epss_same_day_idempotent(db, update_env):
    s, paths, _ = update_env
    run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    q = (
        "MATCH (v:Vulnerability {uid:'CVE-2024-3400'}) "
        "RETURN v.epss AS e, v.epss_date AS d"
    )
    first = db.run(q)[0]
    n = db.run("MATCH (v:Vulnerability) RETURN count(v) AS n")[0]["n"]
    run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    assert db.run(q)[0] == first and first["e"] == pytest.approx(0.99999)
    assert db.run("MATCH (v:Vulnerability) RETURN count(v) AS n")[0]["n"] == n


def test_projection_dropped(db, update_env):
    s, paths, _ = update_env
    assert ensure_ppr_projection(db) and projection_exists(db)
    run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    assert not projection_exists(db)


def test_cli_update_fake(db, update_env, monkeypatch):
    from src import cli

    s, paths, tmp = update_env
    d = tmp / "offline"
    d.mkdir()
    shutil.copy(paths["kev"], d / "kev_mini.json")
    shutil.copy(paths["epss"], d / "epss_mini.json")
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    res = CliRunner().invoke(cli.app, ["update", "--fake", "--offline-dir", str(d)])
    assert res.exit_code == 0, res.output
    assert "new_kev" in res.output
    assert (
        db.run("MATCH (v:Vulnerability {uid:$u}) RETURN count(v) AS n", u=NEW_CVE)[0][
            "n"
        ]
        == 1
    )


def test_failed_run_edges_flagged_and_regenerated_next_run(db, update_env, monkeypatch):
    from src import update

    s, paths, tmp = update_env
    adv = tmp / "advisories"
    adv.mkdir()
    shutil.copy(FIXTURES / "cisa_aa_sample.html", adv / "aa25-001a.html")
    p = {**paths, "advisories": adv}
    real = update.run_extraction

    def boom(*a, **k):
        raise RuntimeError("extraction crashed")

    monkeypatch.setattr(update, "run_extraction", boom)
    with pytest.raises(RuntimeError):
        run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=p)
    # flags persisted although the run died; no watermark stored
    assert _titles(db)["c:0:1"][1] is True and _titles(db)["c:1:1"][1] is True
    assert not (s.data_dir / "processed" / "update_state.json").exists()
    monkeypatch.setattr(update, "run_extraction", real)
    st = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=p)
    t = _titles(db)
    assert t["c:0:1"][1] is False and t["c:1:1"] == ("Fake community report", False)
    assert st.reports_regenerated == st.stale_communities >= 2
    assert st.new_kev == 0  # the crashed run had already loaded it
    state = json.loads((s.data_dir / "processed" / "update_state.json").read_text())
    assert state["last_completed_start"]
    assert db.run("MATCH (u:UpdateState) RETURN count(u) AS n")[0]["n"] == 0
    third = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=p)
    assert (third.new_kev, third.new_docs, third.stale_communities) == (0, 0, 0)


def test_unextracted_existing_doc_is_retried(db, update_env, monkeypatch):
    from src import update

    s, paths, _ = update_env
    db.run("MATCH (d:Document) SET d.extracted_at = null")
    seen = []
    real = update.run_extraction

    def spy(settings, db_, llm, emb, **k):
        seen.append(k["doc_uids"])
        return real(settings, db_, llm, emb, **k)

    monkeypatch.setattr(update, "run_extraction", spy)
    st = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    assert seen == [["doc:AA24-193A"]]
    assert (st.new_docs, st.retried_docs) == (0, 1)
    again = run_update(s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths)
    assert again.retried_docs == 0 and len(seen) == 1
    # mark_done=False (--fake): nothing is retried
    db.run("MATCH (d:Document) SET d.extracted_at = null")
    fake = run_update(
        s, db, fake_update_llm(), HashEmbedder(32), offline_paths=paths, mark_done=False
    )
    assert fake.retried_docs == 0 and len(seen) == 1


def test_online_discovery_uses_created_documents(db, update_env, monkeypatch):
    from src import update
    from src.corpus import cisa

    s, paths, _tmp = update_env
    good, bad = f"{cisa.BASE}/aa25-002a", f"{cisa.BASE}/aa25-003a"
    monkeypatch.setattr(
        cisa,
        "discover_advisories",
        lambda *a, **k: [good, bad, f"{cisa.BASE}/aa24-193a"],
    )

    def fetch(url, settings):
        if url == bad:
            raise OSError("download failed")
        return FIXTURES / "cisa_aa_sample.html"

    monkeypatch.setattr(cisa, "fetch_advisory", fetch)
    monkeypatch.setattr(update, "download_source", lambda *a, **k: paths["kev"])
    monkeypatch.setattr(update, "fetch_epss", lambda *a, **k: paths["epss"])
    monkeypatch.setattr(update, "cve_paths", lambda *a, **k: {})
    seen = []
    real = update.run_extraction

    def spy(settings, db_, llm, emb, **k):
        seen.append(k["doc_uids"])
        return real(settings, db_, llm, emb, **k)

    monkeypatch.setattr(update, "run_extraction", spy)
    st = run_update(s, db, fake_update_llm(), HashEmbedder(32))
    # aa24-193a exists; aa25-003a failed to download and is not passed on
    assert st.new_docs == 1
    assert "doc:AA25-002A" in seen[0] and "doc:AA25-003A" not in seen[0]


def test_cli_fake_requires_offline_dir():
    from src import cli

    res = CliRunner().invoke(cli.app, ["update", "--fake"])
    assert res.exit_code == 1 and "--offline-dir" in res.output
