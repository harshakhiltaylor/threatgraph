"""Cached source downloader. Bulk snapshots go to data/raw/<name>/<YYYY-MM-DD>/<file>;
immutable per-ID records (CVE, NVD) go to data/raw/<cve|nvd>/<CVE-ID>.json and are never re-fetched."""

import json
import logging
import os
import re
import time
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import httpx
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from src.config import Settings

__all__ = [
    "SOURCES",
    "download_source",
    "fetch_cve_records",
    "fetch_epss",
    "fetch_nvd",
    "latest_raw",
]

log = logging.getLogger(__name__)

USER_AGENT = "ThreatGraph-research/0.1"
CVE_URL = "https://cveawg.mitre.org/api/cve/{id}"
NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
EPSS_URL = "https://api.first.org/data/v1/epss"
EPSS_BATCH = 100
NVD_WINDOW_S = 30.0
NVD_LIMIT_NO_KEY = 5
NVD_LIMIT_KEY = 50
MAX_RETRY_AFTER_S = 120.0

SOURCES: dict[str, str] = {
    "attack": "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack-{version}.json",
    "kev": "https://raw.githubusercontent.com/cisagov/kev-data/develop/known_exploited_vulnerabilities.json",
    "cwe": "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip",
    "capec": "https://capec.mitre.org/data/xml/capec_latest.xml",
    "misp_actors": "https://raw.githubusercontent.com/MISP/misp-galaxy/main/clusters/threat-actor.json",
    "ctid_kev": "https://raw.githubusercontent.com/center-for-threat-informed-defense/mappings-explorer/main/mappings/kev/attack-16.1/kev-07.28.2025/enterprise/kev-07.28.2025_attack-16.1-enterprise.json",
}

_CVE_ID = re.compile(r"^CVE-\d{4}-\d{4,}$")
_DATE_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _client() -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=60.0, follow_redirects=True
    )


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    return False


_backoff = wait_exponential(multiplier=1, max=30)


def _wait(state: RetryCallState) -> float:
    exc = state.outcome.exception() if state.outcome else None
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        raw = exc.response.headers.get("Retry-After", "")
        try:
            return min(max(float(raw), 0.0), MAX_RETRY_AFTER_S)
        except ValueError:
            pass
    return _backoff(state)


def _get(client: httpx.Client, url: str, **kwargs) -> httpx.Response:
    """GET with 3 attempts on transport errors, 5xx and 429 (Retry-After honoured)."""
    for attempt in Retrying(
        retry=retry_if_exception(_retryable),
        stop=stop_after_attempt(3),
        wait=_wait,
        sleep=lambda s: _sleep(s),
        reraise=True,
    ):
        with attempt:
            resp = client.get(url, **kwargs)
            resp.raise_for_status()
    return resp


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _raw_dir(settings: Settings) -> Path:
    return settings.data_dir / "raw"


def download_source(name: str, settings: Settings, *, force: bool = False) -> Path:
    url = SOURCES[name].format(version=settings.attack_version)
    filename = Path(urlparse(url).path).name
    path = _raw_dir(settings) / name / date.today().isoformat() / filename
    if path.exists() and not force:
        return path
    with _client() as client:
        resp = _get(client, url)
    _atomic_write(path, resp.content)
    return path


def latest_raw(name: str, settings: Settings) -> Path:
    base = _raw_dir(settings) / name
    dirs = (
        sorted(d for d in base.glob("*") if d.is_dir() and _DATE_DIR.match(d.name))
        if base.exists()
        else []
    )
    for d in reversed(dirs):
        files = sorted(
            f for f in d.iterdir() if f.is_file() and not f.name.startswith(".")
        )
        if files:
            return files[0]
    raise FileNotFoundError(f"no cached download for source {name!r} under {base}")


def _valid_id(cve_id: str) -> bool:
    if _CVE_ID.match(cve_id):
        return True
    log.warning("skipping malformed CVE id %r", cve_id)
    return False


def fetch_cve_records(cve_ids: Iterable[str], settings: Settings) -> dict[str, Path]:
    out: dict[str, Path] = {}
    with _client() as client:
        for raw_id in cve_ids:
            cve_id = raw_id.strip().upper()
            if not _valid_id(cve_id):
                continue
            path = _raw_dir(settings) / "cve" / f"{cve_id}.json"
            if not path.exists():
                try:
                    resp = _get(client, CVE_URL.format(id=cve_id))
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 404:
                        log.warning("CVE record not found: %s", cve_id)
                        continue
                    raise
                _atomic_write(path, resp.content)
            out[raw_id] = path
    return out


def fetch_nvd(cve_ids: Iterable[str], settings: Settings) -> dict[str, Path]:
    key = settings.nvd_api_key
    gap = NVD_WINDOW_S / (NVD_LIMIT_KEY if key else NVD_LIMIT_NO_KEY)
    headers = {"apiKey": key} if key else {}
    out: dict[str, Path] = {}
    fetched = False
    with _client() as client:
        for raw_id in cve_ids:
            cve_id = raw_id.strip().upper()
            if not _valid_id(cve_id):
                continue
            path = _raw_dir(settings) / "nvd" / f"{cve_id}.json"
            if not path.exists():
                if fetched:
                    _sleep(gap)
                fetched = True
                try:
                    resp = _get(
                        client, NVD_URL, params={"cveId": cve_id}, headers=headers
                    )
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 404:
                        log.warning("NVD record not found: %s", cve_id)
                        continue
                    raise
                _atomic_write(path, resp.content)
            out[raw_id] = path
    return out


def fetch_epss(cve_ids: Iterable[str], settings: Settings) -> Path:
    ids = [i.strip().upper() for i in cve_ids]
    rows: list[dict] = []
    with _client() as client:
        for start in range(0, len(ids), EPSS_BATCH):
            batch = ids[start : start + EPSS_BATCH]
            offset = 0
            while True:
                params = {"cve": ",".join(batch), "limit": EPSS_BATCH, "offset": offset}
                body = _get(client, EPSS_URL, params=params).json()
                page = body.get("data", [])
                rows.extend(page)
                offset += len(page)
                if not page or offset >= int(body.get("total", 0)):
                    break
    path = _raw_dir(settings) / "epss" / date.today().isoformat() / "epss.json"
    _atomic_write(path, json.dumps({"data": rows}).encode())
    return path
