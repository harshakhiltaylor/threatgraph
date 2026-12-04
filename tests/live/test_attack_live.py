import pytest

from src.ingest.attack import parse_attack, revoked_map
from src.ingest.download import download_source, latest_raw

pytestmark = pytest.mark.live


def test_parse_real_bundle(settings):
    try:
        path = latest_raw("attack", settings)
    except FileNotFoundError:
        path = download_source("attack", settings)
    b = parse_attack(path, settings.attack_version)
    c = b.counts()
    print(dict(sorted(c.items())))
    assert c["ThreatActor"] >= 150
    assert c.get("EXPLOITS", 0) >= 1
    assert any(n.label == "Analytic" and n.props["platforms"] for n in b.nodes)
    assert len(revoked_map(path)) > 0
