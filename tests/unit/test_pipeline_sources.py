from src.ingest import pipeline


def test_cached_attack_of_other_version_is_not_used(tmp_settings, monkeypatch):
    old = (
        tmp_settings.data_dir
        / "raw"
        / "attack"
        / "2026-01-01"
        / "enterprise-attack-19.0.json"
    )
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    fresh = tmp_settings.data_dir / "new.json"
    calls = []
    monkeypatch.setattr(
        pipeline, "download_source", lambda n, s: calls.append(n) or fresh
    )
    assert pipeline._source("attack", tmp_settings, None) == fresh
    assert calls == ["attack"]


def test_cached_source_used_without_download(tmp_settings, monkeypatch):
    cached = (
        tmp_settings.data_dir
        / "raw"
        / "kev"
        / "2026-01-01"
        / "known_exploited_vulnerabilities.json"
    )
    cached.parent.mkdir(parents=True)
    cached.write_text("{}")
    monkeypatch.setattr(
        pipeline, "download_source", lambda n, s: (_ for _ in ()).throw(AssertionError)
    )
    assert pipeline._source("kev", tmp_settings, None) == cached


def test_offline_missing_key_skips(tmp_settings):
    assert pipeline._source("cwe", tmp_settings, {}) is None
