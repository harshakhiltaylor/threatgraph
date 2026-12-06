"""CISA joint-advisory (AA) discovery, fetch and parse, with ATT&CK/CVE gold labels.

Gold labels come from the advisories' own ATT&CK tables; those tables are removed from the
section text so extraction evaluation cannot simply read the answer off the page."""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from src.config import Settings
from src.ids import extract_ids
from src.ingest import download as dl
from src.ingest.cwe_capec import resolve_revoked

__all__ = [
    "Advisory",
    "Section",
    "discover_advisories",
    "fetch_advisory",
    "parse_advisory",
    "save_gold",
]

log = logging.getLogger(__name__)

# Verified live 2026-12-04: the Drupal sitemap lists every advisory page (177 AA URLs, 2018-2026,
# in one un-paged urlset; the sitemap index only has "default" and "documents", the latter has
# no advisories). The HTML listing's advisory-type facet is ignored server-side and its
# fulltext search is not an enumeration (aa25 -> 3 hits), so neither is used.
SITEMAP_URL = "https://www.cisa.gov/default/sitemap.xml"
BASE = "https://www.cisa.gov/news-events/cybersecurity-advisories"
# cisa.gov's WAF answers 403 to httpx's default "Accept-Encoding: gzip, deflate" (verified
# live, repeatable) but accepts a bare "gzip"; the User-Agent stays ThreatGraph-research/0.1.
_HEADERS = {"Accept-Encoding": "gzip"}

_AA_PATH = re.compile(
    r"/news-events/cybersecurity-advisories/(aa(\d{2})-(\d{3})[a-z])$", re.IGNORECASE
)
_BOILERPLATE = re.compile(r"This product is provided subject to", re.IGNORECASE)
_IOC_HEADER = re.compile(
    r"\b(?:IPs?|Domains?|Hash(?:es)?|SHA-?256|MD5)\b", re.IGNORECASE
)
_DROP_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "svg",
)


@dataclass
class Section:
    heading: str
    text: str


@dataclass
class Advisory:
    doc_id: str
    title: str
    url: str
    published: date
    sections: list[Section]
    gold_techniques: set[str] = field(default_factory=set)
    gold_cves: set[str] = field(default_factory=set)


def _doc_id(url: str) -> str:
    m = _AA_PATH.search(urlparse(url).path)
    if not m:
        raise ValueError(f"not a CISA AA advisory URL: {url!r}")
    return m.group(1).upper()


doc_id = _doc_id


def _sort_key(doc_id: str) -> tuple[int, int, str]:
    m = re.match(r"AA(\d{2})-(\d{3})([A-Z])$", doc_id)
    return int(m.group(1)), int(m.group(2)), m.group(3)


def discover_advisories(settings: Settings, max_n: int) -> list[str]:
    """Up to ``max_n`` AA advisory URLs from the CISA sitemap, newest first (by the date
    encoded in the id), deduplicated, absolute."""
    with dl._client() as client:
        xml = dl._get(client, SITEMAP_URL, headers=_HEADERS).text
    ids: set[str] = set()
    for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", xml):
        m = _AA_PATH.search(urlparse(loc).path)
        if m:
            ids.add(m.group(1).upper())
    ordered = sorted(ids, key=_sort_key, reverse=True)
    return [f"{BASE}/{i.lower()}" for i in ordered[:max_n]]


def fetch_advisory(url: str, settings: Settings) -> Path:
    """Download the advisory HTML once; cached immutably at data/raw/cisa/<doc_id>.html."""
    path = settings.data_dir / "raw" / "cisa" / f"{_doc_id(url).lower()}.html"
    if path.exists():
        return path
    with dl._client() as client:
        resp = dl._get(client, url, headers=_HEADERS)
    dl._atomic_write(path, resp.content)
    return path


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _published(soup: BeautifulSoup, doc_id: str) -> date:
    """Release-date <time> field, else article:published_time meta, else the date encoded in
    the id (AA<yy>-<day-of-year><letter>)."""
    candidates: list[str] = []
    t = soup.select_one(".c-field--name-field-release-date time")
    if t:
        candidates.append(t.get("datetime") or t.get_text())
    for key, attr in (("article:published_time", "property"), ("dcterms.date", "name")):
        m = soup.find("meta", attrs={attr: key})
        if m and m.get("content"):
            candidates.append(m["content"])
    for c in candidates:
        try:
            return datetime.fromisoformat(c.strip()).date()
        except ValueError:
            continue
    m = re.match(r"AA(\d{2})-(\d{3})", doc_id)
    return date(2000 + int(m.group(1)), 1, 1) + timedelta(days=int(m.group(2)) - 1)


def _is_ioc_table(table: Tag) -> bool:
    row = table.find("tr")
    cells = row.find_all(["th", "td"]) if row else []
    return any(_IOC_HEADER.search(c.get_text(" ")) for c in cells)


def parse_advisory(html: str, url: str) -> Advisory:
    doc_id = _doc_id(url)
    soup = BeautifulSoup(html, "lxml")
    h1 = soup.find("h1")
    og = soup.find("meta", property="og:title")
    title = (
        _norm(h1.get_text(" "))
        if h1
        else _norm(re.sub(r"\s*\|\s*CISA$", "", og["content"]))
        if og
        else doc_id
    )
    published = _published(soup, doc_id)

    body = soup.select_one(".l-full__main") or soup.find("main") or soup.body or soup
    for tag in body.find_all(_DROP_TAGS):
        tag.decompose()
    for p in body.find_all(string=_BOILERPLATE):
        parent = p.find_parent(["p", "li", "div"]) or p.parent
        parent.decompose()

    gold_cves = set(extract_ids(body.get_text(" "))["cve"])
    gold_techniques: set[str] = set()
    for table in body.find_all("table"):
        ids = extract_ids(table.get_text(" "))["technique"]
        if ids:
            gold_techniques |= ids
            table.decompose()
        elif _is_ioc_table(table):
            table.decompose()

    sections: list[Section] = []
    heading, parts = title, []
    skip: set[int] = set()

    def flush() -> None:
        text = _norm(" ".join(parts))
        if text:
            sections.append(Section(heading, text))

    for node in list(body.descendants):
        if isinstance(node, Tag) and node.name in ("h2", "h3"):
            flush()
            heading, parts = _norm(node.get_text(" ")), []
            skip.update(id(s) for s in node.descendants)
        elif (
            isinstance(node, NavigableString)
            and not isinstance(node, Comment)
            and id(node) not in skip
        ):
            parts.append(str(node))
    flush()

    return Advisory(doc_id, title, url, published, sections, gold_techniques, gold_cves)


def _merge_json(path: Path, new: dict[str, list[str]]) -> None:
    """Merge ``new`` into the JSON object at ``path`` (entries for re-processed docs are
    replaced, all others kept) and write atomically."""
    merged: dict[str, list[str]] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                merged = loaded
        except json.JSONDecodeError:
            log.warning("%s unreadable; rewriting from scratch", path)
    merged.update(new)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def save_gold(
    advisories: list[Advisory],
    settings: Settings,
    revoked: dict[str, str] | None = None,
    known: set[str] | None = None,
) -> Path:
    """Write ``gold_techniques.json`` (``{doc_id: [technique ids]}``) and
    ``gold_text_ids.json`` (same shape: the subset of technique IDs literally present in the
    kept section text, so extraction F1 can also be reported on gold IDs absent from the text).
    IDs are remapped through ``revoked`` then, if ``known`` is given, dropped when not in it;
    counts are logged per document."""

    def clean(raw: set[str]) -> tuple[set[str], int, int]:
        ids: set[str] = set()
        remapped = 0
        for tid in raw:
            cur = resolve_revoked(tid, revoked) if revoked else tid
            remapped += cur != tid
            ids.add(cur)
        dropped = 0
        if known is not None:
            dropped = len(ids - known)
            ids &= known
        return ids, remapped, dropped

    gold: dict[str, list[str]] = {}
    in_text: dict[str, list[str]] = {}
    for adv in advisories:
        ids, remapped, dropped = clean(adv.gold_techniques)
        if remapped or dropped:
            log.info(
                "%s: gold techniques remapped=%d dropped=%d",
                adv.doc_id,
                remapped,
                dropped,
            )
        text_ids, _, _ = clean(
            extract_ids(" ".join(s.text for s in adv.sections))["technique"]
        )
        gold[adv.doc_id] = sorted(ids)
        in_text[adv.doc_id] = sorted(ids & text_ids)
    out_dir = settings.data_dir / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "gold_techniques.json"
    _merge_json(path, gold)
    _merge_json(out_dir / "gold_text_ids.json", in_text)
    return path
