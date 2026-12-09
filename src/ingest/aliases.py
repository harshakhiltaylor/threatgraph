from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pycountry

from src.graphmodel import SECTORS, EdgeRow, GraphBatch, NodeRow, slug

log = logging.getLogger(__name__)

SOURCE = "misp"
_SUFFIXES = (" group", " team", " apt")

# Real distinct MISP `cfr-target-category` values (lowercased) -> SECTORS keys.
# Anything absent (e.g. "private sector", "civil society", "ngos", "media") -> sector:other.
CATEGORY_TO_SECTOR: dict[str, str] = {
    "government": "government-facilities",
    "government agencies and services": "government-facilities",
    "government institutions": "government-facilities",
    "intergovernmental": "government-facilities",
    "military": "government-facilities",
    "defense": "defense-industrial-base",
    "defense industrial base": "defense-industrial-base",
    "defense contractor": "defense-industrial-base",
    "aerospace": "defense-industrial-base",
    "education": "education",
    "universities": "education",
    "energy": "energy",
    "energy company": "energy",
    "petroleum": "energy",
    "healthcare": "healthcare-public-health",
    "health": "healthcare-public-health",
    "medical": "healthcare-public-health",
    "biomedical": "healthcare-public-health",
    "pharmaceuticals": "healthcare-public-health",
    "covid-19 research organizations": "healthcare-public-health",
    "finance": "financial-services",
    "financial": "financial-services",
    "financial services": "financial-services",
    "cryptocurrency": "financial-services",
    "high-tech": "information-technology",
    "information technology": "information-technology",
    "semiconductor industry": "information-technology",
    "electronics manufacturers": "critical-manufacturing",
    "telecommunications": "communications",
    "telecoms": "communications",
    "telecomms": "communications",
    "transportation": "transportation-systems",
    "transportation systems": "transportation-systems",
    "rail": "transportation-systems",
    "aviation": "transportation-systems",
    "logistics": "transportation-systems",
    "manufacturing": "critical-manufacturing",
    "critical manufacturing": "critical-manufacturing",
    "automotive": "critical-manufacturing",
    "food and agriculture": "food-agriculture",
    "retail": "commercial-facilities",
    "hospitality": "commercial-facilities",
    "travel": "commercial-facilities",
    "gambling companies": "commercial-facilities",
    "gambling websites": "commercial-facilities",
    "gaming": "commercial-facilities",
    "construction": "commercial-facilities",
}


@dataclass
class MispActor:
    name: str
    synonyms: list[str] = field(default_factory=list)
    country: str | None = None
    target_categories: list[str] = field(default_factory=list)


def normalize_name(s: str) -> str:
    """Lowercase, punctuation -> space, collapse, drop group/team/apt suffix, drop all spaces.

    A name that is only a suffix word ("APT") keeps it ("apt"), since the suffix needs a
    preceding word. Names with no alphanumerics normalise to "" (callers must ignore "").
    """
    t = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    stripped = True
    while stripped:
        stripped = False
        for suf in _SUFFIXES:
            if t.endswith(suf):
                t = t[: -len(suf)].rstrip()
                stripped = True
    return t.replace(" ", "")


def parse_misp_actors(path) -> list[MispActor]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[MispActor] = []
    for v in data.get("values", []):
        name = (v.get("value") or "").strip()
        if not name:
            continue
        meta = v.get("meta") or {}
        country = meta.get("country")
        out.append(
            MispActor(
                name=name,
                synonyms=[str(s) for s in meta.get("synonyms", []) if str(s).strip()],
                country=country
                if isinstance(country, str) and country.strip()
                else None,
                target_categories=list(meta.get("cfr-target-category", [])),
            )
        )
    return out


def _country(raw: str | None):
    if not raw:
        return None
    raw = raw.strip()
    c = pycountry.countries.get(alpha_2=raw.upper()) if len(raw) == 2 else None
    if c is None:
        try:
            c = pycountry.countries.lookup(raw)
        except LookupError:
            return None
    return c


def _sectors(categories: list[str]) -> list[str]:
    seen: list[str] = []
    for cat in categories:
        s = CATEGORY_TO_SECTOR.get(cat.strip().lower(), "other")
        if s not in seen:
            seen.append(s)
    return seen


def misp_enrichment(actors: list[MispActor], attack_batch: GraphBatch) -> GraphBatch:
    index: dict[str, set[str]] = {}
    group_name: dict[str, str] = {}
    for n in attack_batch.nodes:
        if n.label != "ThreatActor":
            continue
        group_name[n.uid] = n.props.get("name", "")
        for x in [n.props.get("name", ""), *n.props.get("aliases", [])]:
            k = normalize_name(x)
            if k:
                index.setdefault(k, set()).add(n.uid)

    out = GraphBatch()
    seen_nodes: set[tuple[str, str]] = set()

    def add_node(label: str, uid: str, props: dict) -> None:
        if (label, uid) not in seen_nodes:
            seen_nodes.add((label, uid))
            out.nodes.append(NodeRow(label, uid, props))

    for a in actors:
        names = [a.name, *a.synonyms]
        primary = (
            index.get(normalize_name(a.name), set())
            if normalize_name(a.name)
            else set()
        )
        if len(primary) > 1:
            log.warning(
                "MISP actor %r primary name matches multiple groups %s; skipped",
                a.name,
                sorted(primary),
            )
            continue
        if primary:
            hits = primary
        else:
            hits = set()
            for x in a.synonyms:
                k = normalize_name(x)
                if k:
                    hits |= index.get(k, set())
            if len(hits) > 1:
                log.warning(
                    "MISP actor %r synonyms match multiple ATT&CK groups %s; skipped",
                    a.name,
                    sorted(hits),
                )
                continue
        if hits:
            uid = next(iter(hits))
            known = group_name[uid].lower()
            aliases = []
            for x in names:
                other = (
                    index.get(normalize_name(x), set()) - {uid}
                    if normalize_name(x)
                    else set()
                )
                if other:
                    log.warning(
                        "MISP alias %r of %r belongs to %s, not added to %s",
                        x,
                        a.name,
                        sorted(other),
                        uid,
                    )
                elif x.lower() != known:
                    aliases.append(x)
            out.nodes.append(NodeRow("ThreatActor", uid, {"aliases": aliases}))
        else:
            uid = f"ta:{slug(a.name)}"
            if uid == "ta:":
                continue
            out.nodes.append(
                NodeRow(
                    "ThreatActor",
                    uid,
                    {"name": a.name, "aliases": list(a.synonyms), "from_misp": True},
                )
            )
        src = ("ThreatActor", uid)

        c = _country(a.country)
        if c is not None:
            add_node("Country", f"country:{c.alpha_2}", {"name": c.name})
            out.edges.append(
                EdgeRow(
                    "ORIGINATES_FROM", src, ("Country", f"country:{c.alpha_2}"), SOURCE
                )
            )
        for s in _sectors(a.target_categories):
            add_node("Sector", f"sector:{s}", {"name": SECTORS[s]})
            out.edges.append(EdgeRow("TARGETS", src, ("Sector", f"sector:{s}"), SOURCE))
    return out
