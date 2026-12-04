"""CISA joint-advisory (AA) discovery, fetch and parse, with ATT&CK/CVE gold labels.

Gold labels come from the advisories' own ATT&CK tables; those tables are removed from the
section text so extraction evaluation cannot simply read the answer off the page."""

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin, urlparse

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

# Verified live 2026-12-04: the listing is server-rendered and paginated with ``page=N``
# (0-based, 10 items/page). The advisory-type facet (``f[0]=advisory_type:94``) is NOT applied
# server-side and the unfiltered list is dominated by KEV alerts, so we use the working
# ``search_api_fulltext=aa<yy>`` query once per year and filter hrefs to AA advisory paths.
LISTING_URL = "https://www.cisa.gov/news-events/cybersecurity-advisories"
BASE = "https://www.cisa.gov/news-events/cybersecurity-advisories"
SEARCH_PARAM = "search_api_fulltext"
PAGE_PARAM = "page"
FIRST_YEAR = 2020
MAX_PAGES_PER_YEAR = 30
REQUEST_GAP_S = 1.0
# cisa.gov's WAF answers 403 to httpx's default "Accept-Encoding: gzip, deflate" (verified
# live, repeatable) but accepts a bare "gzip"; the User-Agent stays ThreatGraph-research/0.1.
_HEADERS = {"Accept-Encoding": "gzip"}

_AA_PATH = re.compile(r"/news-events/cybersecurity-advisories/(aa(\d{2})-(\d{3})[a-z])$", re.IGNORECASE)
_BOILERPLATE = re.compile(r"This product is provided subject to", re.IGNORECASE)
_IOC_HEADER = re.compile(r"\b(?:IPs?|Domains?|Hash(?:es)?|SHA-?256|MD5)\b", re.IGNORECASE)
_DROP_TAGS = ("script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg")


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


def _listing_page(client, year2: str, page: int) -> list[str]:
    params = {SEARCH_PARAM: f"aa{year2}", PAGE_PARAM: page}
    soup = BeautifulSoup(dl._get(client, LISTING_URL, params=params, headers=_HEADERS).text, "lxml")
    out: list[str] = []
    for a in soup.find_all("a", href=True):
        path = urlparse(urljoin(LISTING_URL, a["href"])).path
        m = _AA_PATH.search(path)
        if m and m.group(2) == year2:
            out.append(f"{BASE}/{m.group(1)}")
    return out


def discover_advisories(settings: Settings, max_n: int) -> list[str]:
    """Up to ``max_n`` AA advisory URLs, newest year first, listing order within a year."""
    urls: list[str] = []
    seen: set[str] = set()
    first = True
    with dl._client() as client:
        for year in range(date.today().year, FIRST_YEAR - 1, -1):
            for page in range(MAX_PAGES_PER_YEAR):
                if len(urls) >= max_n:
                    return urls[:max_n]
                if not first:
                    dl._sleep(REQUEST_GAP_S)
                first = False
                new = [u for u in dict.fromkeys(_listing_page(client, f"{year % 100:02d}", page)) if u not in seen]
                if not new:
                    break
                seen.update(new)
                urls.extend(new)
    return urls[:max_n]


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
    title = _norm(h1.get_text(" ")) if h1 else _norm(re.sub(r"\s*\|\s*CISA$", "", og["content"])) if og else doc_id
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
        elif isinstance(node, NavigableString) and not isinstance(node, Comment) and id(node) not in skip:
            parts.append(str(node))
    flush()

    return Advisory(doc_id, title, url, published, sections, gold_techniques, gold_cves)


def save_gold(
    advisories: list[Advisory],
    settings: Settings,
    revoked: dict[str, str] | None = None,
    known: set[str] | None = None,
) -> Path:
    """Write ``{doc_id: [technique ids]}``. IDs are remapped through ``revoked`` then, if
    ``known`` is given, IDs outside it are dropped. Counts are logged per document."""
    out: dict[str, list[str]] = {}
    for adv in advisories:
        ids: set[str] = set()
        remapped = 0
        for tid in adv.gold_techniques:
            cur = resolve_revoked(tid, revoked) if revoked else tid
            remapped += cur != tid
            ids.add(cur)
        dropped = 0
        if known is not None:
            dropped = len(ids - known)
            ids &= known
        if remapped or dropped:
            log.info("%s: gold techniques remapped=%d dropped=%d", adv.doc_id, remapped, dropped)
        out[adv.doc_id] = sorted(ids)
    path = settings.data_dir / "processed" / "gold_techniques.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    return path
