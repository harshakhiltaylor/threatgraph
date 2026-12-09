import json
import re
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

from src.corpus import cisa
from src.corpus.cisa import (
    Advisory,
    Section,
    discover_advisories,
    fetch_advisory,
    parse_advisory,
    save_gold,
)
from src.ids import extract_ids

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
    tables = BeautifulSoup((FIX / "cisa_aa_sample.html").read_text(), "lxml").find_all(
        "table"
    )
    attack = [tb for tb in tables if extract_ids(tb.get_text(" "))["technique"]]
    assert len(attack) == 9
    assert (
        set().union(*(extract_ids(tb.get_text(" "))["technique"] for tb in attack))
        == adv.gold_techniques
    )
    for tb in (
        attack
    ):  # no cell text of any ATT&CK table survives (whole "Use" cells, not just IDs)
        for row in tb.find_all("tr")[1:]:
            use = " ".join(row.find_all("td")[-1].get_text(" ").split())
            assert use and use not in " ".join(body.split())
    # inline mentions in prose are real content and stay (hence gold_text_ids.json)
    assert extract_ids(body)["technique"]


def test_discover_filters(respx_mock, tmp_settings):
    respx_mock.get(cisa.SITEMAP_URL).respond(
        text=(FIX / "cisa_sitemap_sample.xml").read_text()
    )
    urls = discover_advisories(tmp_settings, 5)
    assert urls and all(re.search(r"/aa\d{2}-\d{3}[a-z]$", u) for u in urls)
    assert all(u.startswith("https://www.cisa.gov/") for u in urls)
    assert len(urls) == len(set(urls)) <= 5


def test_discover_sorted_newest_first_dedup_and_cut(respx_mock, tmp_settings):
    locs = [
        "aa24-193a",
        "aa25-010b",
        "aa25-010a",
        "aa19-024a",
        "aa25-100a",
        "aa25-010a",
        "ar25-001a",
        "aa26-001a/extra",
    ]
    xml = (
        "<urlset>"
        + "".join(f"<url><loc>{cisa.BASE}/{x}</loc></url>" for x in locs)
        + "<url><loc>https://www.cisa.gov/news-events/alerts/2026/01/01/aa26-999a</loc></url></urlset>"
    )
    route = respx_mock.get(cisa.SITEMAP_URL).respond(text=xml)
    got = discover_advisories(tmp_settings, 10)
    assert [u.rsplit("/", 1)[1] for u in got] == [
        "aa25-100a",
        "aa25-010b",
        "aa25-010a",
        "aa24-193a",
        "aa19-024a",
    ]
    assert discover_advisories(tmp_settings, 2) == got[:2]
    assert route.calls[0].request.headers["accept-encoding"] == "gzip"


def test_fetch_advisory_caches(respx_mock, tmp_settings):
    route = respx_mock.get(URL).respond(text="<html>hi</html>")
    p = fetch_advisory(URL, tmp_settings)
    assert p == tmp_settings.data_dir / "raw" / "cisa" / "aa24-193a.html"
    assert p.read_text() == "<html>hi</html>"
    assert fetch_advisory(URL, tmp_settings) == p
    assert route.call_count == 1
    assert route.calls[0].request.headers["user-agent"] == "ThreatGraph-research/0.1"
    assert (
        route.calls[0].request.headers["accept-encoding"] == "gzip"
    )  # cisa.gov WAF 403s the httpx default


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
    assert (
        "NAVTEXT" not in adv.sections[0].text
        and "FOOTERTEXT" not in adv.sections[1].text
    )
    assert "var x" not in adv.sections[0].text
    assert adv.gold_cves == {"CVE-2024-3400"}
    assert adv.gold_techniques == {"T1059.001"}
    assert "T1059" not in adv.sections[1].text


def test_published_meta_then_id_fallback():
    meta = '<meta property="article:published_time" content="2023-05-06T00:00:00Z"/>'
    assert parse_advisory(_html("<h2>A</h2><p>x</p>", meta), URL).published == date(
        2023, 5, 6
    )
    # no metadata: AA24-193A encodes year 2024, day-of-year 193 -> 2024-07-11
    assert parse_advisory(_html("<h2>A</h2><p>x</p>"), URL).published == date(
        2024, 7, 11
    )


def _adv(doc_id, techs):
    return Advisory(
        doc_id, "t", "u", date(2024, 1, 1), [Section("h", "x")], set(techs), set()
    )


def test_save_gold_remaps_drops_and_shape(tmp_settings):
    advs = [
        _adv("AA24-001A", {"T1086", "T1059.001", "T9999"}),
        _adv("AA20-002B", set()),
    ]
    path = save_gold(
        advs,
        tmp_settings,
        revoked={"T1086": "T1059.001", "T1": "T1059"},
        known={"T1059.001", "T1566"},
    )
    assert path == tmp_settings.data_dir / "processed" / "gold_techniques.json"
    assert json.loads(path.read_text()) == {"AA24-001A": ["T1059.001"], "AA20-002B": []}
    path = save_gold(advs, tmp_settings)  # no revoked/known: raw ids
    assert json.loads(path.read_text())["AA24-001A"] == ["T1059.001", "T1086", "T9999"]


def test_save_gold_text_ids_file(tmp_settings):
    adv = Advisory(
        "AA24-001A",
        "t",
        "u",
        date(2024, 1, 1),
        [Section("h", "saw T1059.001 and T1086 and T1036 here")],
        {"T1059.001", "T1086", "T1574"},
        set(),
    )
    save_gold(
        [adv],
        tmp_settings,
        revoked={"T1086": "T1059.001"},
        known={"T1059.001", "T1574", "T1036"},
    )
    proc = tmp_settings.data_dir / "processed"
    assert json.loads((proc / "gold_techniques.json").read_text()) == {
        "AA24-001A": ["T1059.001", "T1574"]
    }
    # only gold IDs literally in text (T1036 is prose-only, not gold; T1574 is table-only)
    assert json.loads((proc / "gold_text_ids.json").read_text()) == {
        "AA24-001A": ["T1059.001"]
    }


def test_save_gold_merges_existing_docs(tmp_settings):
    save_gold(
        [_adv("AA24-001A", {"T1059.001"}), _adv("AA24-002A", {"T1566"})], tmp_settings
    )
    save_gold([_adv("AA24-003A", {"T1190"})], tmp_settings)
    path = tmp_settings.data_dir / "processed" / "gold_techniques.json"
    assert json.loads(path.read_text()) == {
        "AA24-001A": ["T1059.001"],
        "AA24-002A": ["T1566"],
        "AA24-003A": ["T1190"],
    }
    save_gold([_adv("AA24-001A", {"T1003"})], tmp_settings)  # re-process A only
    got = json.loads(path.read_text())
    assert got["AA24-001A"] == ["T1003"]
    assert got["AA24-002A"] == ["T1566"] and got["AA24-003A"] == ["T1190"]
    save_gold([], tmp_settings)  # empty update keeps everything
    assert len(json.loads(path.read_text())) == 3
    assert len(json.loads((path.parent / "gold_text_ids.json").read_text())) == 3
