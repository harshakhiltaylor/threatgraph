import zipfile
from pathlib import Path

from src.graphmodel import EdgeRow, GraphBatch
from src.ingest.ctid import parse_ctid_kev
from src.ingest.cwe_capec import parse_capec, parse_cwe, unmapped_ids

FIX = Path(__file__).parent.parent / "fixtures"
MT = {"exploitation_technique", "primary_impact", "secondary_impact", "uncategorized"}


def test_cwe():
    b = parse_cwe(FIX / "cwe_mini.xml")
    assert any(e.type == "CHILD_OF" for e in b.edges)
    assert any(e.type == "EXPLOITED_BY_PATTERN" for e in b.edges)


def test_cwe_details():
    b = parse_cwe(FIX / "cwe_mini.xml")
    uids = {n.uid for n in b.nodes}
    assert uids == {"CWE-77", "CWE-74"}  # deprecated + category skipped
    assert all(n.label == "Weakness" for n in b.nodes)
    n = next(n for n in b.nodes if n.uid == "CWE-77")
    assert n.props["name"] == "Command Injection" and n.props["abstraction"] == "Class"
    assert (
        n.props["description"]
        == "The product constructs a command using externally-influenced input."
    )
    child = [(e.src, e.dst) for e in b.edges if e.type == "CHILD_OF"]
    assert child == [(("Weakness", "CWE-77"), ("Weakness", "CWE-74"))]
    pats = {e.dst for e in b.edges if e.type == "EXPLOITED_BY_PATTERN"}
    assert pats == {("AttackPattern", "CAPEC-136"), ("AttackPattern", "CAPEC-88")}
    assert all(e.source == "cwe" for e in b.edges)
    assert not any(n.label == "AttackPattern" for n in b.nodes)


def test_cwe_zip_matches_xml(tmp_path):
    z = tmp_path / "cwec_latest.xml.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(FIX / "cwe_mini.xml", "cwec_v5.0.xml")
    assert parse_cwe(z) == parse_cwe(FIX / "cwe_mini.xml")


def test_capec_maps_to():
    b = parse_capec(FIX / "capec_mini.xml")
    assert ("AttackPattern", "CAPEC-88") in {
        e.src for e in b.edges if e.type == "MAPS_TO"
    }


def test_capec_normalises_and_skips():
    b = parse_capec(FIX / "capec_mini.xml")
    assert {n.uid for n in b.nodes} == {"CAPEC-88", "CAPEC-132"}
    n = next(n for n in b.nodes if n.uid == "CAPEC-88")
    assert n.props["likelihood"] == "High" and n.props["severity"] == "Very High"
    dsts = {(e.src[1], e.dst) for e in b.edges if e.type == "MAPS_TO"}
    assert dsts == {
        ("CAPEC-88", ("Technique", "T1190")),
        ("CAPEC-132", ("Technique", "T1574.010")),
        ("CAPEC-132", ("Technique", "T1566.001")),
    }
    assert all(e.source == "capec" for e in b.edges)


def test_ctid_remaps_revoked():
    b = parse_ctid_kev(FIX / "ctid_kev_mini.json", {"T1086": "T1059.001"})
    assert ("Technique", "T1059.001") in {e.dst for e in b.edges}
    assert ("Technique", "T1086") not in {e.dst for e in b.edges}
    assert {e.props["mapping_type"] for e in b.edges} <= MT


def test_ctid_details():
    b = parse_ctid_kev(FIX / "ctid_kev_mini.json", {"T1086": "T1059.001"})
    assert b.nodes == []
    got = {(e.src[1], e.dst[1], e.props["mapping_type"]) for e in b.edges}
    assert got == {
        ("CVE-2024-3400", "T1190", "exploitation_technique"),
        ("CVE-2021-1111", "T1059.001", "primary_impact"),
        ("CVE-2021-2222", "T1566.001", "secondary_impact"),
        ("CVE-2021-3333", "T1190", "uncategorized"),
        ("CVE-2021-7777", "T1000", "primary_impact"),
    }
    assert len(b.edges) == 5  # duplicate deduped
    assert all(
        e.source == "ctid" and e.src[0] == "Vulnerability" and e.dst[0] == "Technique"
        for e in b.edges
    )


def test_ctid_chain_and_cycle():
    rev = {"T1086": "T1064", "T1064": "T1059.001", "T1000": "T1001", "T1001": "T1000"}
    b = parse_ctid_kev(FIX / "ctid_kev_mini.json", rev)
    dsts = {e.dst[1] for e in b.edges}
    assert "T1059.001" in dsts and "T1086" not in dsts and "T1064" not in dsts
    assert "T1000" in dsts or "T1001" in dsts  # cycle: no crash, no invented id


def test_unmapped_ids():
    b = GraphBatch(
        edges=[
            EdgeRow("ENABLES", ("Vulnerability", "CVE-1"), ("Technique", "T1"), "ctid"),
            EdgeRow("ENABLES", ("Vulnerability", "CVE-1"), ("Technique", "T2"), "ctid"),
        ]
    )
    assert unmapped_ids(b, {"T1"}) == {"T2"}


def test_capec_remaps_revoked():
    p = FIX / "capec_revoked.xml"
    b = parse_capec(p, {"T1086": "T1059.001"})
    dsts = {e.dst for e in b.edges if e.type == "MAPS_TO"}
    assert dsts == {("Technique", "T1059.001")}
    raw = {e.dst for e in parse_capec(p).edges}
    assert raw == {("Technique", "T1086"), ("Technique", "T1059.001")}
