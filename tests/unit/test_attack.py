import json
from pathlib import Path

from src.ingest.attack import parse_attack, revoked_map, save_revoked_map

FIX = Path(__file__).parent.parent / "fixtures"
BUNDLE = FIX / "attack_mini.json"


def _node(b, uid):
    return next(n for n in b.nodes if n.uid == uid)


def test_parse_counts_and_skips():
    b = parse_attack(BUNDLE, "20.1")
    c = b.counts()
    uids = {n.uid for n in b.nodes}
    assert c["Technique"] == 3 and "T9999" not in uids and "T1086" not in uids
    g = _node(b, "G0016")
    assert "Cozy Bear" in g.props["aliases"] and "APT29" not in g.props["aliases"]
    assert any(e.type == "USES" and e.props["procedure"] for e in b.edges)
    assert {e.type for e in b.edges} >= {
        "IN_TACTIC",
        "SUBTECHNIQUE_OF",
        "USES",
        "ATTRIBUTED_TO",
        "MITIGATES",
        "DETECTS",
        "HAS_ANALYTIC",
        "USES_DATA",
    }
    assert all(e.source == "attack" for e in b.edges)
    assert _node(b, "AN0001").props["platforms"]


def test_node_props():
    b = parse_attack(BUNDLE, "20.1")
    t = _node(b, "T1059.001")
    assert t.label == "Technique" and t.props["is_subtechnique"] is True
    assert t.props["attack_version"] == "20.1" and t.props["platforms"] == ["Windows"]
    assert t.props["url"].endswith("T1059.001") and t.props["stix_id"].startswith(
        "attack-pattern--"
    )
    assert _node(b, "S0154").props["kind"] == "malware"
    assert _node(b, "S0002").props["kind"] == "tool"
    assert _node(b, "TA0002").props["shortname"] == "execution"
    assert _node(b, "M1032").props["name"]
    assert _node(b, "DC0001").label == "DataComponent"
    assert _node(b, "DET0001").label == "DetectionStrategy"
    assert _node(b, "C0024").props["stix_id"]


def test_edges_direction_and_drops():
    b = parse_attack(BUNDLE, "20.1")
    E = {(e.type, e.src, e.dst) for e in b.edges}
    assert ("IN_TACTIC", ("Technique", "T1059.001"), ("Tactic", "TA0002")) in E
    assert ("SUBTECHNIQUE_OF", ("Technique", "T1059.001"), ("Technique", "T1059")) in E
    assert ("ATTRIBUTED_TO", ("Campaign", "C0024"), ("ThreatActor", "G0016")) in E
    assert ("MITIGATES", ("Mitigation", "M1032"), ("Technique", "T1059.001")) in E
    assert (
        "DETECTS",
        ("DetectionStrategy", "DET0001"),
        ("Technique", "T1059.001"),
    ) in E
    assert (
        "HAS_ANALYTIC",
        ("DetectionStrategy", "DET0001"),
        ("Analytic", "AN0001"),
    ) in E
    assert ("USES_DATA", ("Analytic", "AN0001"), ("DataComponent", "DC0001")) in E
    assert not [
        e
        for e in b.edges
        if "T9999" in (e.src[1], e.dst[1]) or "T1086" in (e.src[1], e.dst[1])
    ]
    u = next(
        e
        for e in b.edges
        if e.type == "USES" and e.src[1] == "G0016" and e.dst[1] == "T1190"
    )
    assert u.props["refs"] == ["https://example.com/a"]


def test_exploits_edges():
    b = parse_attack(BUNDLE, "20.1")
    ex = [e for e in b.edges if e.type == "EXPLOITS"]
    got = {(e.src, e.dst) for e in ex}
    assert (("Campaign", "C0024"), ("Vulnerability", "CVE-2020-10148")) in got
    assert (("Software", "S0154"), ("Vulnerability", "CVE-2024-3400")) in got
    assert all(e.source == "attack" and e.props["procedure"] for e in ex)
    vulns = [n for n in b.nodes if n.label == "Vulnerability"]
    assert {n.uid for n in vulns} == {"CVE-2020-10148", "CVE-2024-3400"}
    assert all(n.props == {} for n in vulns)


def test_revoked_map(tmp_settings):
    m = revoked_map(BUNDLE)
    assert m["T1086"] == "T1059.001"
    p = save_revoked_map(m, tmp_settings)
    assert p == tmp_settings.data_dir / "processed" / "attack_revoked.json"
    assert json.loads(p.read_text())["T1086"] == "T1059.001"


def test_revoked_chain_and_cycle(tmp_path):
    def o(i, eid, **kw):
        return {
            "type": "attack-pattern",
            "id": f"attack-pattern--{i}",
            "revoked": kw.get("revoked", False),
            "external_references": [
                {"source_name": "mitre-attack", "external_id": eid}
            ],
        }

    def r(a, b):
        return {
            "type": "relationship",
            "relationship_type": "revoked-by",
            "source_ref": f"attack-pattern--{a}",
            "target_ref": f"attack-pattern--{b}",
        }

    objs = [
        o(1, "T1", revoked=True),
        o(2, "T2", revoked=True),
        o(3, "T3"),
        o(4, "T4", revoked=True),
        o(5, "T5", revoked=True),
        r(1, 2),
        r(2, 3),
        r(4, 5),
        r(5, 4),
    ]
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"type": "bundle", "objects": objs}))
    m = revoked_map(p)
    assert m["T1"] == "T3" and m["T2"] == "T3" and "T4" not in m and "T5" not in m
