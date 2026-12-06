import pytest

from app.components import (
    DEFAULT_COLOR,
    NODE_COLORS,
    exposure_df,
    md_escape,
    safe_answer_markdown,
    subgraph_html,
)

COLS = [
    "asset",
    "cve",
    "product",
    "criticality",
    "epss",
    "ransomware",
    "actors",
    "techniques",
    "mitigations",
]


class FakeDB:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def run(self, query, **params):
        self.calls.append((query, params))
        return self.rows


def _row(
    src,
    dst,
    rel="USES",
    auth=True,
    sl=("ThreatActor",),
    dl=("Technique",),
    sn=None,
    dn=None,
):
    return {
        "src": src, "src_labels": list(sl), "src_name": sn or src,
        "rel": rel, "authoritative": auth,
        "dst": dst, "dst_labels": list(dl), "dst_name": dn or dst,
    }  # fmt: skip


@pytest.fixture
def fake_db_rows():
    return FakeDB([_row("G0001", "T1190"), _row("G0001", "T1059", auth=False)])


def test_subgraph_html_marks_llm_edges(fake_db_rows):
    html = subgraph_html(fake_db_rows, {"G0001", "T1190"})
    assert "dashes" in html and "G0001" in html
    assert fake_db_rows.calls[0][1]["uids"]


def test_dashes_only_for_non_authoritative():
    auth = subgraph_html(FakeDB([_row("A", "B")]), {"A", "B"})
    llm = subgraph_html(FakeDB([_row("A", "B", auth=False)]), {"A", "B"})
    assert '"dashes": false' in auth and '"dashes": true' not in auth
    assert '"dashes": true' in llm


def test_escapes_untrusted_names():
    evil = "<script>alert(1)</script>"
    html = subgraph_html(FakeDB([_row("A", "B", sn=evil, dn=evil)]), {"A", "B"})
    assert evil not in html
    assert "<script>alert" not in html
    assert "\\u0026lt;script\\u0026gt;alert(1)" in html  # escaped, then JSON-encoded


def test_max_nodes_cap():
    rows = [_row("hub", f"node-{i}") for i in range(20)]
    db = FakeDB(rows)
    html = subgraph_html(db, {"hub"}, max_nodes=5)
    assert db.calls[0][1]["max_nodes"] == 5
    assert '"id": "node-3"' in html
    assert '"id": "node-4"' not in html and '"id": "node-10"' not in html


def test_colour_by_label():
    html = subgraph_html(FakeDB([_row("A", "B", dl=("Mystery",))]), {"A", "B"})
    assert NODE_COLORS["ThreatActor"] in html
    assert DEFAULT_COLOR in html


def test_empty_subgraph_renders():
    assert "<html" in subgraph_html(FakeDB([]), set()).lower()


def test_exposure_df():
    df = exposure_df(
        [{"asset": "vpn-01", "cve": "CVE-2024-3400", "epss": 0.9, "ransomware": True,
          "actors": ["a", "b"], "techniques": [], "mitigations": [], "product": "p",
          "criticality": "high"}]
    )  # fmt: skip
    assert list(df.columns) == COLS
    assert df.loc[0, "actors"] == "a, b"


def test_exposure_df_empty():
    df = exposure_df([])
    assert df.empty and list(df.columns) == COLS


def test_label_plain_text_title_escaped():
    html = subgraph_html(FakeDB([_row("A", "B", sn="AT&T", dn="x")]), {"A", "B"})
    # pyvis JSON-encodes "&" as \\u0026; parsed by the browser it is a plain "AT&T"
    assert '"label": "AT\\u0026T"' in html


def test_prefers_run_read():
    class RR(FakeDB):
        def run_read(self, query, **params):
            self.calls.append(("read", params))
            return []

    db = RR([])
    subgraph_html(db, {"A"})
    assert db.calls[0][0] == "read"


def test_md_escape():
    assert md_escape("a*b_[c](d)") == "a\\*b\\_\\[c\\]\\(d\\)"


def test_title_has_name_escaped():
    html = subgraph_html(FakeDB([_row("A", "B", sn="AT&T", dn="x")]), {"A", "B"})
    assert "AT\\u0026amp;T - A" in html


def test_subgraph_html_makes_no_external_asset_requests(fake_db_rows):
    import re

    html = subgraph_html(fake_db_rows, {"G0001", "T1190"})
    assert not re.search(r"<script[^>]*\ssrc=[\"']https?://", html)
    assert not re.search(r"<link[^>]*\shref=[\"']https?://", html)
    assert "cdn.jsdelivr.net" not in html


def test_safe_answer_markdown_strips_images_and_autolinks():
    text = (
        "See ![x](http://evil.test/?q=secret) and ![](https://e.test/a.png) "
        "then <https://evil.test/p> and https://evil.test/raw?x=1 plus "
        "[advisory](https://cisa.gov/aa) [F1] T1190."
    )
    out = safe_answer_markdown(text)
    assert "evil.test" not in out and "e.test" not in out and "![" not in out
    assert "advisory" in out and "[F1]" in out and "T1190" in out
