import pytest

from app.components import DEFAULT_COLOR, NODE_COLORS, exposure_df, subgraph_html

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
