"""CWE and CAPEC parsers (lxml, namespace-agnostic via ``local-name()``).

Node emission: ``parse_cwe`` emits ``Weakness`` nodes, ``parse_capec`` emits
``AttackPattern`` nodes. Neither emits ``Technique`` or stub ``AttackPattern``
nodes: edge endpoints are only MATCHed by the loader, and the ingest pipeline
loads ATT&CK, KEV, CAPEC and CWE nodes first. An invalid or unknown ID
therefore drops its edge instead of creating an orphan stub.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

from lxml import etree

from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ids import id_kind


def _ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _root(data: bytes) -> etree._Element:
    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)
    return etree.fromstring(data, parser)


def _read(path: Path) -> bytes:
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [n for n in zf.namelist() if n.lower().endswith(".xml")]
            if len(members) != 1:
                raise ValueError(
                    f"expected exactly one XML member in {path}, got {members}"
                )
            return zf.read(members[0])
    return path.read_bytes()


def _text(el: etree._Element, name: str) -> str:
    return _ws(str(el.xpath(f"string(*[local-name()='{name}'])")))


def parse_cwe(path: Path) -> GraphBatch:
    """Parse ``cwec_latest.xml.zip`` or a plain CWE ``.xml`` into Weakness nodes and edges."""
    root = _root(_read(path))
    batch = GraphBatch()
    for w in root.xpath("//*[local-name()='Weaknesses']/*[local-name()='Weakness']"):
        if w.get("Status") == "Deprecated" or not w.get("ID"):
            continue
        uid = f"CWE-{w.get('ID')}"
        batch.nodes.append(
            NodeRow(
                "Weakness",
                uid,
                {
                    "name": w.get("Name", ""),
                    "description": _text(w, "Description"),
                    "abstraction": w.get("Abstraction", ""),
                },
            )
        )
        rels = w.xpath(
            "*[local-name()='Related_Weaknesses']/*[local-name()='Related_Weakness']"
            "[@Nature='ChildOf'][@View_ID='1000']"
        )
        for r in rels:
            if r.get("CWE_ID"):
                batch.edges.append(
                    EdgeRow(
                        "CHILD_OF",
                        ("Weakness", uid),
                        ("Weakness", f"CWE-{r.get('CWE_ID')}"),
                        "cwe",
                    )
                )
        pats = w.xpath(
            "*[local-name()='Related_Attack_Patterns']/*[local-name()='Related_Attack_Pattern']"
        )
        for p in pats:
            if p.get("CAPEC_ID"):
                batch.edges.append(
                    EdgeRow(
                        "EXPLOITED_BY_PATTERN",
                        ("Weakness", uid),
                        ("AttackPattern", f"CAPEC-{p.get('CAPEC_ID')}"),
                        "cwe",
                    )
                )
    return batch


def _technique_id(raw: str) -> str | None:
    raw = raw.strip().upper()
    if not raw:
        return None
    tid = raw if raw.startswith("T") else f"T{raw}"
    return tid if id_kind(tid) == "technique" else None


def resolve_revoked(tid: str, revoked: dict[str, str]) -> str:
    """Follow ``revoked`` (old -> current) chains to the end; stop on a cycle."""
    seen = {tid}
    cur = tid
    while cur in revoked and revoked[cur] not in seen:
        cur = revoked[cur]
        seen.add(cur)
    return cur


def parse_capec(path: Path, revoked: dict[str, str] | None = None) -> GraphBatch:
    """Parse a CAPEC ``.xml`` into AttackPattern nodes and MAPS_TO (ATT&CK) edges.

    If ``revoked`` is given, revoked technique IDs are remapped to their current ID.
    """
    root = _root(Path(path).read_bytes())
    batch = GraphBatch()
    for ap in root.xpath(
        "//*[local-name()='Attack_Patterns']/*[local-name()='Attack_Pattern']"
    ):
        if ap.get("Status") == "Deprecated" or not ap.get("ID"):
            continue
        uid = f"CAPEC-{ap.get('ID')}"
        batch.nodes.append(
            NodeRow(
                "AttackPattern",
                uid,
                {
                    "name": ap.get("Name", ""),
                    "description": _text(ap, "Description"),
                    "likelihood": _text(ap, "Likelihood_Of_Attack"),
                    "severity": _text(ap, "Typical_Severity"),
                },
            )
        )
        seen: set[str] = set()
        entries = ap.xpath(
            "*[local-name()='Taxonomy_Mappings']/*[local-name()='Taxonomy_Mapping']"
            "[@Taxonomy_Name='ATTACK']/*[local-name()='Entry_ID']"
        )
        for e in entries:
            tid = _technique_id(e.text or "")
            if tid and revoked:
                tid = resolve_revoked(tid, revoked)
                if id_kind(tid) != "technique":
                    tid = None
            if tid and tid not in seen:
                seen.add(tid)
                batch.edges.append(
                    EdgeRow(
                        "MAPS_TO", ("AttackPattern", uid), ("Technique", tid), "capec"
                    )
                )
    return batch


def unmapped_ids(batch: GraphBatch, known_uids: set[str]) -> set[str]:
    """Return edge destination uids that are not in ``known_uids`` (for logging)."""
    return {e.dst[1] for e in batch.edges if e.dst[1] not in known_uids}
