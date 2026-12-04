import json
import re
from datetime import date
from pathlib import Path

import httpx

from src.corpus import cisa
from src.corpus.cisa import (
    Advisory,
    Section,
    discover_advisories,
    fetch_advisory,
    parse_advisory,
    save_gold,
)

FIX = Path(__file__).parent.parent / "fixtures"
URL = "https://www.cisa.gov/news-events/cybersecurity-advisories/aa24-193a"


def _html(body: str, head: str = "") -> str:
    return (
        f"<html><head><title>t</title>{head}</head><body><nav>NAVTEXT</nav><main>"
        f'<div class="l-full__header"><h1>My Title</h1></div><div class="l-full__main">{body}</div>'
        "</main><footer>FOOTERTEXT</footer></body></html>"
    )


def test_parse_removes_attack_tables_and_keeps_gold():
    adv = parse_advisory((FIX / "cisa_aa_sample.html").read_text(), URL)
    assert adv.doc_id == "AA24-193A" and len(adv.gold_techniques) >= 5
    body = "\n".join(s.text for s in adv.sections)
    assert not any(t in body for t in ("Technique Title",)) and len(adv.sections) >= 3
    assert adv.published == date(2024, 7, 11)
    assert adv.title.startswith("CISA Red Team")
    assert "This product is provided subject to" not in body
    assert "Related Advisories" not in body


def test_discover_filters(respx_mock, tmp_settings, monkeypatch):
    monkeypatch.setattr(cisa.dl, "_sleep", lambda s: None)
    respx_mock.get(url__startswith="https://www.cisa.gov/news-events/cybersecurity-advisories").respond(
        text=(FIX / "cisa_listing_sample.html").read_text()
    )
    urls = discover_advisories(tmp_settings, 5)
    assert urls and all(re.search(r"/aa\d{2}-\d{3}[a-z]$", u) for u in urls)
    assert all(u.startswith("https://www.cisa.gov/") for u in urls)
    assert len(urls) == len(set(urls)) <= 5


def test_discover_paginates_newest_first_and_stops(respx_mock, tmp_settings, monkeypatch):
    monkeypatch.setattr(cisa.dl, "_sleep", lambda s: None)

    def listing(*ids):
        links = "".join(f'<a href="/news-events/cybersecurity-advisories/{i}">x</a>' for i in ids)
        return f"<html><body>{links}<a href='/news-events/alerts/2026/1/1/x'>alert</a></body></html>"

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        year, page = q.get("search_api_fulltext"), int(q.get("page", "0"))
        pages = {
            ("aa26", 0): ["aa26-002a", "aa26-001a"],
            ("aa26", 1): ["aa26-001a"],  # duplicate only -> stop paging this year
            ("aa25", 0): ["aa25-100a"],
        }
        return httpx.Response(200, text=listing(*pages.get((year, page), [])))

    respx_mock.get(url__startswith=cisa.LISTING_URL).mock(side_effect=handler)
    urls = discover_advisories(tmp_settings, 10)
    assert urls[:3] == [f"{cisa.BASE}/aa26-002a", f"{cisa.BASE}/aa26-001a", f"{cisa.BASE}/aa25-100a"]
    assert len(set(urls)) == len(urls)
    assert discover_advisories(tmp_settings, 2) == urls[:2]


def test_fetch_advisory_caches(respx_mock, tmp_settings):
    route = respx_mock.get(URL).respond(text="<html>hi</html>")
    p = fetch_advisory(URL, tmp_settings)
    assert p == tmp_settings.data_dir / "raw" / "cisa" / "aa24-193a.html"
    assert p.read_text() == "<html>hi</html>"
    assert fetch_advisory(URL, tmp_settings) == p
    assert route.call_count == 1
    assert route.calls[0].request.headers["user-agent"] == "ThreatGraph-research/0.1"
    assert route.calls[0].request.headers["accept-encoding"] == "gzip"  # cisa.gov WAF 403s the httpx default


def test_ioc_tables_removed_other_tables_kept():
    html = _html(
        "<h2>IOCs</h2><p>intro</p>"
        "<table><tr><th>IP Address</th><th>Note</th></tr><tr><td>1.2.3.4</td><td>c2</td></tr></table>"
        "<table><tr><th>SHA256</th></tr><tr><td>abcd</td></tr></table>"
        "<h2>Other</h2><table><tr><th>Finding</th><th>Fix</th></tr><tr><td>weakpw</td><td>mfa</td></tr></table>"
    )
    adv = parse_advisory(html, URL)
    body = "\n".join(s.text for s in adv.sections)
    assert "1.2.3.4" not in body and "abcd" not in body
    assert "weakpw" in body and "intro" in body
    assert adv.gold_techniques == set()


def test_boilerplate_removed_whitespace_normalised_and_empty_dropped():
    html = _html(
        "<h2>A</h2><p>hello\n\n   world</p><script>var x=1;</script>"
        "<h2>Disclaimer</h2><p>This product is provided subject to this Notification and this Privacy.</p>"
        "<h3>Empty</h3><h3>B</h3><p>CVE-2024-3400 exploited.</p>"
        "<table><tr><th>ID</th><th>Use</th></tr><tr><td>T1059.001</td><td>ps</td></tr></table>"
    )
    adv = parse_advisory(html, URL)
    assert [s.heading for s in adv.sections] == ["A", "B"]
    assert adv.sections[0].text == "hello world"
    assert "NAVTEXT" not in adv.sections[0].text and "FOOTERTEXT" not in adv.sections[1].text
    assert "var x" not in adv.sections[0].text
    assert adv.gold_cves == {"CVE-2024-3400"}
    assert adv.gold_techniques == {"T1059.001"}
    assert "T1059" not in adv.sections[1].text


def test_published_meta_then_id_fallback():
    meta = '<meta property="article:published_time" content="2023-05-06T00:00:00Z"/>'
    assert parse_advisory(_html("<h2>A</h2><p>x</p>", meta), URL).published == date(2023, 5, 6)
    # no metadata: AA24-193A encodes year 2024, day-of-year 193 -> 2024-07-11
    assert parse_advisory(_html("<h2>A</h2><p>x</p>"), URL).published == date(2024, 7, 11)


def _adv(doc_id, techs):
    return Advisory(doc_id, "t", "u", date(2024, 1, 1), [Section("h", "x")], set(techs), set())


def test_save_gold_remaps_drops_and_shape(tmp_settings):
    advs = [_adv("AA24-001A", {"T1086", "T1059.001", "T9999"}), _adv("AA20-002B", set())]
    path = save_gold(advs, tmp_settings, revoked={"T1086": "T1059.001", "T1": "T1059"}, known={"T1059.001", "T1566"})
    assert path == tmp_settings.data_dir / "processed" / "gold_techniques.json"
    assert json.loads(path.read_text()) == {"AA24-001A": ["T1059.001"], "AA20-002B": []}
    path = save_gold(advs, tmp_settings)  # no revoked/known: raw ids
    assert json.loads(path.read_text())["AA24-001A"] == ["T1059.001", "T1086", "T9999"]
