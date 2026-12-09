import json
import os

import httpx
import pytest

from src.ingest import download
from src.ingest.download import (
    SOURCES,
    download_source,
    fetch_cve_records,
    fetch_epss,
    fetch_nvd,
    latest_raw,
)


@pytest.fixture(autouse=True)
def sleeps(monkeypatch):
    calls: list[float] = []
    monkeypatch.setattr(download, "_sleep", calls.append)
    return calls


def test_download_caches(respx_mock, tmp_settings):
    route = respx_mock.get(SOURCES["kev"]).respond(json={"vulnerabilities": []})
    p1 = download_source("kev", tmp_settings)
    p2 = download_source("kev", tmp_settings)
    assert p1 == p2 and route.call_count == 1 and p1.exists()


def test_download_force_refetches(respx_mock, tmp_settings):
    route = respx_mock.get(SOURCES["kev"]).respond(json={"vulnerabilities": []})
    download_source("kev", tmp_settings)
    download_source("kev", tmp_settings, force=True)
    assert route.call_count == 2


def test_download_sends_user_agent(respx_mock, tmp_settings):
    route = respx_mock.get(SOURCES["kev"]).respond(json={})
    download_source("kev", tmp_settings)
    assert route.calls[0].request.headers["user-agent"] == "ThreatGraph-research/0.1"


def test_attack_url_uses_pinned_version(respx_mock, tmp_settings):
    url = SOURCES["attack"].format(version=tmp_settings.attack_version)
    assert url.endswith("enterprise-attack-20.1.json")
    route = respx_mock.get(url).respond(json={"objects": []})
    p = download_source("attack", tmp_settings)
    assert route.call_count == 1
    assert p.name == "enterprise-attack-20.1.json"


def test_cwe_zip_stored_as_is(respx_mock, tmp_settings):
    respx_mock.get(SOURCES["cwe"]).respond(content=b"PK\x03\x04zipbytes")
    p = download_source("cwe", tmp_settings)
    assert p.name == "cwec_latest.xml.zip" and p.read_bytes() == b"PK\x03\x04zipbytes"


def test_unknown_source(tmp_settings):
    with pytest.raises(KeyError):
        download_source("nope", tmp_settings)


def test_429_honours_retry_after(respx_mock, tmp_settings, sleeps):
    route = respx_mock.get(SOURCES["kev"]).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json={}),
        ]
    )
    download_source("kev", tmp_settings)
    assert route.call_count == 2 and sleeps == [7.0]


def test_5xx_retries_with_backoff_then_raises(respx_mock, tmp_settings, sleeps):
    route = respx_mock.get(SOURCES["kev"]).respond(503)
    with pytest.raises(httpx.HTTPStatusError):
        download_source("kev", tmp_settings)
    assert route.call_count == 3 and sleeps == [1.0, 2.0]
    assert not list((tmp_settings.data_dir / "raw").rglob("*.json"))


def test_transport_error_retried(respx_mock, tmp_settings):
    route = respx_mock.get(SOURCES["kev"]).mock(
        side_effect=[httpx.ConnectError("boom"), httpx.Response(200, json={})]
    )
    assert download_source("kev", tmp_settings).exists()
    assert route.call_count == 2


def test_404_not_retried(respx_mock, tmp_settings):
    route = respx_mock.get(SOURCES["kev"]).respond(404)
    with pytest.raises(httpx.HTTPStatusError):
        download_source("kev", tmp_settings)
    assert route.call_count == 1


def test_failed_write_leaves_no_partial_cache(respx_mock, tmp_settings, monkeypatch):
    respx_mock.get(SOURCES["kev"]).respond(json={"a": 1})

    def boom(src, dst):
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        download_source("kev", tmp_settings)
    leftovers = [p for p in (tmp_settings.data_dir / "raw").rglob("*") if p.is_file()]
    assert leftovers == []


def test_cve_records_skip_404(respx_mock, tmp_settings):
    respx_mock.get("https://cveawg.mitre.org/api/cve/CVE-2024-3400").respond(
        json={"cveMetadata": {"cveId": "CVE-2024-3400"}}
    )
    respx_mock.get("https://cveawg.mitre.org/api/cve/CVE-1999-0000").respond(404)
    got = fetch_cve_records(["CVE-2024-3400", "CVE-1999-0000"], tmp_settings)
    assert set(got) == {"CVE-2024-3400"}
    assert (
        got["CVE-2024-3400"]
        == tmp_settings.data_dir / "raw" / "cve" / "CVE-2024-3400.json"
    )


def test_cve_record_cached_not_refetched(respx_mock, tmp_settings):
    route = respx_mock.get("https://cveawg.mitre.org/api/cve/CVE-2024-3400").respond(
        json={"x": 1}
    )
    fetch_cve_records(["CVE-2024-3400"], tmp_settings)
    fetch_cve_records(["CVE-2024-3400"], tmp_settings)
    assert route.call_count == 1


def test_cve_invalid_id_skipped(respx_mock, tmp_settings):
    assert fetch_cve_records(["../../etc/passwd"], tmp_settings) == {}


def test_epss_batches_of_100(respx_mock, tmp_settings):
    route = respx_mock.get(
        url__startswith="https://api.first.org/data/v1/epss"
    ).respond(json={"data": []})
    fetch_epss([f"CVE-2024-{i:04d}" for i in range(250)], tmp_settings)
    assert route.call_count == 3


def test_epss_merges_and_paginates(respx_mock, tmp_settings):
    def row(i):
        return {"cve": f"CVE-2024-{i:04d}", "epss": "0.1"}

    def handler(request):
        offset = int(request.url.params.get("offset", 0))
        if offset == 0:
            return httpx.Response(
                200,
                json={"total": 3, "offset": 0, "limit": 2, "data": [row(0), row(1)]},
            )
        return httpx.Response(
            200, json={"total": 3, "offset": 2, "limit": 2, "data": [row(2)]}
        )

    route = respx_mock.get(url__startswith="https://api.first.org/data/v1/epss").mock(
        side_effect=handler
    )
    p = fetch_epss(["CVE-2024-0000", "CVE-2024-0001", "CVE-2024-0002"], tmp_settings)
    assert route.call_count == 2
    assert [r["cve"] for r in json.loads(p.read_text())["data"]] == [
        "CVE-2024-0000",
        "CVE-2024-0001",
        "CVE-2024-0002",
    ]


def test_nvd_sends_api_key_and_rate_limits(respx_mock, tmp_settings, sleeps):
    s = tmp_settings.model_copy(update={"nvd_api_key": "k3y"})
    route = respx_mock.get(
        url__startswith="https://services.nvd.nist.gov/rest/json/cves/2.0"
    ).respond(json={"vulnerabilities": []})
    got = fetch_nvd(["CVE-2024-0001", "CVE-2024-0002"], s)
    assert set(got) == {"CVE-2024-0001", "CVE-2024-0002"}
    assert all(c.request.headers["apiKey"] == "k3y" for c in route.calls)
    assert sleeps == [0.6]
    assert got["CVE-2024-0001"].parent.name == "nvd"


def test_nvd_no_key_slower_and_no_header(respx_mock, tmp_settings, sleeps):
    route = respx_mock.get(
        url__startswith="https://services.nvd.nist.gov/rest/json/cves/2.0"
    ).respond(json={})
    fetch_nvd(["CVE-2024-0001", "CVE-2024-0002"], tmp_settings)
    assert "apikey" not in route.calls[0].request.headers
    assert sleeps == [6.0]


def test_latest_raw_picks_newest_dated_folder(tmp_settings):
    base = tmp_settings.data_dir / "raw" / "kev"
    for d in ("2026-01-02", "2026-03-04", "2025-12-31"):
        (base / d).mkdir(parents=True)
        (base / d / "known_exploited_vulnerabilities.json").write_text("{}")
    assert latest_raw("kev", tmp_settings).parent.name == "2026-03-04"


def test_latest_raw_missing(tmp_settings):
    with pytest.raises(FileNotFoundError):
        latest_raw("kev", tmp_settings)
