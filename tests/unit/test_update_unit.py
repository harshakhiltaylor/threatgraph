import json
from contextlib import nullcontext
from types import SimpleNamespace

import src.ingest.download as dl
from src.update import UpdateStats


def test_update_stats_is_dataclass_of_four_ints():
    st = UpdateStats(new_kev=1, new_docs=2, stale_communities=3, reports_regenerated=3)
    assert (st.new_kev, st.new_docs, st.stale_communities, st.reports_regenerated) == (
        1,
        2,
        3,
        3,
    )


def test_fetch_epss_same_day_overwrites_cleanly(tmp_settings, monkeypatch):
    bodies = iter(
        [
            {
                "data": [{"cve": "CVE-1", "epss": "0.1", "percentile": "0.2"}],
                "total": 1,
            },
            {
                "data": [{"cve": "CVE-1", "epss": "0.3", "percentile": "0.4"}],
                "total": 1,
            },
        ]
    )
    monkeypatch.setattr(dl, "_client", lambda: nullcontext(object()))
    monkeypatch.setattr(
        dl, "_get", lambda client, url, **k: SimpleNamespace(json=lambda: next(bodies))
    )
    p1 = dl.fetch_epss(["CVE-1"], tmp_settings)
    p2 = dl.fetch_epss(["CVE-1"], tmp_settings)
    assert p1 == p2
    assert json.loads(p2.read_text())["data"][0]["epss"] == "0.3"
    assert len(list(p2.parent.iterdir())) == 1  # no temp or duplicate files left
