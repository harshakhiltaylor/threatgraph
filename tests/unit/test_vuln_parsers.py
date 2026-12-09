import json
from pathlib import Path

from src.ingest.cve import parse_cve_record
from src.ingest.epss import parse_epss
from src.ingest.kev import parse_kev, resolve_kev_products

FIX = Path(__file__).parent.parent / "fixtures"


def _node(b, uid):
    return next(n for n in b.nodes if n.uid == uid)


def _cve(tmp_path, cna=None, adp=None, cve="CVE-2099-0001"):
    containers = {"cna": cna or {}}
    if adp is not None:
        containers["adp"] = adp
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"cveMetadata": {"cveId": cve}, "containers": containers}))
    return p


def _cvss(key, score, version):
    return {
        key: {"baseScore": score, "vectorString": f"v{version}", "version": version}
    }


def test_kev():
    b = parse_kev(FIX / "kev_mini.json")
    v = {n.uid: n for n in b.nodes if n.label == "Vulnerability"}
    assert v["CVE-2024-3400"].props["in_kev"] and isinstance(
        v["CVE-2024-3400"].props["ransomware_use"], bool
    )
    assert v["CVE-2024-10441"].props["ransomware_use"] is True
    assert v["CVE-2026-87887"].props["ransomware_use"] is False
    p = v["CVE-2024-3400"].props
    assert p["kev_date_added"] and p["kev_due_date"] and p["kev_name"]
    assert p["kev_required_action"] and p["short_description"]
    prod = _node(b, "kev:palo-alto-networks:pan-os")
    assert prod.label == "Product" and prod.props["unresolved"] is True
    assert prod.props["aliases"] == ["Palo Alto Networks PAN-OS"]
    assert {
        e.dst[1]
        for e in b.edges
        if e.type == "HAS_WEAKNESS" and e.src[1] == "CVE-2024-3400"
    } == {
        "CWE-20",
        "CWE-77",
    }
    assert _node(b, "CWE-77").label == "Weakness"
    assert all(e.source == "kev" for e in b.edges)


def test_kev_skips_non_cwe(tmp_path):
    p = tmp_path / "k.json"
    p.write_text(
        json.dumps(
            {
                "vulnerabilities": [
                    {
                        "cveID": "CVE-2099-1",
                        "vendorProject": "V",
                        "product": "P",
                        "cwes": ["NVD-CWE-Other", "NVD-CWE-noinfo", "CWE-79"],
                    }
                ]
            }
        )
    )
    b = parse_kev(p)
    assert {e.dst[1] for e in b.edges if e.type == "HAS_WEAKNESS"} == {"CWE-79"}
    assert {n.uid for n in b.nodes if n.label == "Weakness"} == {"CWE-79"}


def test_cve_record_cpe_and_adp():
    b = parse_cve_record(FIX / "cve_CVE-2024-3400.json")
    assert any(n.uid == "cpe:paloaltonetworks:pan-os" for n in b.nodes)
    v = _node(b, "CVE-2024-3400")
    assert v.props["cvss_score"] == 10.0
    assert v.props["cvss_version"] == "3.1" and v.props["severity"] == "CRITICAL"
    assert (
        v.props["cvss_vector"].startswith("CVSS:3.1/")
        and v.props["published"]
        and v.props["description"]
    )
    assert _node(b, "vendor:paloaltonetworks").label == "Vendor"
    assert (
        _node(b, "cpe:paloaltonetworks:pan-os").props["name"]
        == "paloaltonetworks pan-os"
    )
    assert any(
        e.type == "MADE_BY" and e.dst[1] == "vendor:paloaltonetworks" for e in b.edges
    )
    aff = next(e for e in b.edges if e.type == "AFFECTS")
    assert aff.source == "cvelist" and aff.props["versions"] == [
        "10.2.0",
        "11.0.0",
        "11.1.0",
    ]
    assert {e.dst[1] for e in b.edges if e.type == "HAS_WEAKNESS"} == {
        "CWE-77",
        "CWE-20",
    }


def test_cvss_falls_back_to_adp(tmp_path):
    p = _cve(
        tmp_path,
        adp=[
            {
                "providerMetadata": {"shortName": "CISA-ADP"},
                "metrics": [_cvss("cvssV3_1", 9.8, "3.1")],
            }
        ],
    )
    props = _node(parse_cve_record(p), "CVE-2099-0001").props
    assert props["cvss_score"] == 9.8 and props["cvss_version"] == "3.1"


def test_cvss_prefers_highest_version_and_cna(tmp_path):
    cna = {
        "metrics": [
            _cvss("cvssV2_0", 5.0, "2.0"),
            _cvss("cvssV3_0", 7.0, "3.0"),
            _cvss("cvssV4_0", 8.7, "4.0"),
        ]
    }
    adp = [
        {
            "providerMetadata": {"shortName": "CISA-ADP"},
            "metrics": [_cvss("cvssV3_1", 9.8, "3.1")],
        }
    ]
    props = _node(parse_cve_record(_cve(tmp_path, cna, adp)), "CVE-2099-0001").props
    assert (props["cvss_score"], props["cvss_version"]) == (8.7, "4.0")
    cna = {"metrics": [_cvss("cvssV2_0", 5.0, "2.0"), _cvss("cvssV3_0", 7.0, "3.0")]}
    props = _node(parse_cve_record(_cve(tmp_path, cna, adp)), "CVE-2099-0001").props
    assert (props["cvss_score"], props["cvss_version"]) == (7.0, "3.0")


def test_cve_skips_nvd_cwe_and_wildcard_cpes(tmp_path):
    cna = {
        "problemTypes": [
            {
                "descriptions": [
                    {
                        "type": "CWE",
                        "cweId": "NVD-CWE-Other",
                        "description": "NVD-CWE-Other",
                    }
                ]
            },
            {"descriptions": [{"type": "CWE", "cweId": "NVD-CWE-noinfo"}]},
            {"descriptions": [{"type": "CWE", "cweId": "CWE-79"}]},
        ],
        "affected": [
            {
                "cpes": [
                    "cpe:2.3:a:*:thing:1.0:*:*:*:*:*:*:*",
                    "cpe:2.3:a:acme:-:1.0:*:*:*:*:*:*:*",
                ]
            },
            {
                "cpes": [
                    "cpe:2.3:a:acme:widget:*:*:*:*:*:*:*:*",
                    "cpe:2.3:a:acme:widget:-:*:*:*:*:*:*:*",
                ]
            },
            {
                "cpes": [
                    "cpe:2.3:a:acme:widget:2.0:*:*:*:*:*:*:*",
                    "cpe:2.3:a:acme:widget:1.5:*:*:*:*:*:*:*",
                    "junk",
                ]
            },
        ],
    }
    b = parse_cve_record(_cve(tmp_path, cna))
    assert {e.dst[1] for e in b.edges if e.type == "HAS_WEAKNESS"} == {"CWE-79"}
    assert {n.uid for n in b.nodes if n.label == "Product"} == {"cpe:acme:widget"}
    assert next(e for e in b.edges if e.type == "AFFECTS").props["versions"] == [
        "1.5",
        "2.0",
    ]


def test_cve_malformed_does_not_crash(tmp_path):
    p = _cve(
        tmp_path,
        {
            "metrics": "x",
            "affected": [None, {"cpes": "x"}],
            "problemTypes": [1],
            "descriptions": [None],
        },
        [None],
    )
    b = parse_cve_record(p)
    assert [n.uid for n in b.nodes] == ["CVE-2099-0001"] and not b.edges


def test_resolve_kev_products():
    r = resolve_kev_products(
        parse_kev(FIX / "kev_mini.json"),
        parse_cve_record(FIX / "cve_CVE-2024-3400.json"),
    )
    aff = [e for e in r.edges if e.type == "AFFECTS" and e.src[1] == "CVE-2024-3400"]
    assert {e.dst[1] for e in aff} == {"cpe:paloaltonetworks:pan-os"}
    assert all(e.source == "kev" for e in aff)
    cpe = _node(r, "cpe:paloaltonetworks:pan-os")
    assert (
        cpe.label == "Product" and "Palo Alto Networks PAN-OS" in cpe.props["aliases"]
    )
    assert not any(n.uid == "kev:palo-alto-networks:pan-os" for n in r.nodes)


def test_resolve_keeps_kev_product_without_cpe():
    r = resolve_kev_products(
        parse_kev(FIX / "kev_mini.json"),
        parse_cve_record(FIX / "cve_CVE-2024-3400.json"),
    )
    aff = [e for e in r.edges if e.type == "AFFECTS" and e.src[1] == "CVE-2024-10441"]
    assert [e.dst[1] for e in aff] == ["kev:synology:diskstation-manager-dsm"]
    prod = _node(r, "kev:synology:diskstation-manager-dsm")
    assert prod.props["unresolved"] is True
    ends = {n.uid for n in r.nodes}
    assert all(e.dst[1] in ends and e.src[1] in ends for e in r.edges)


def test_epss():
    b = parse_epss(FIX / "epss_mini.json")
    assert next(iter(b.nodes)).props["epss"] > 0
    n = _node(b, "CVE-2023-4966")
    assert n.label == "Vulnerability"
    assert isinstance(n.props["epss"], float) and isinstance(
        n.props["epss_percentile"], float
    )
    assert (
        n.props["epss_percentile"] == 0.99997 and n.props["epss_date"] == "2026-12-03"
    )
    assert b.edges == []


def test_parse_cve_records_isolates_bad_record(tmp_path, caplog):
    import logging

    from src.ingest.cve import parse_cve_records

    bad = tmp_path / "CVE-2000-0001.json"
    bad.write_text("<html>not json</html>")
    paths = {"CVE-2000-0001": bad, "CVE-2024-3400": FIX / "cve_CVE-2024-3400.json"}
    with caplog.at_level(logging.WARNING):
        batch, failed = parse_cve_records(paths)
    assert failed == 1
    assert "CVE-2000-0001" in caplog.text
    assert any(n.uid == "CVE-2024-3400" for n in batch.nodes)
