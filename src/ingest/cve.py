from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path

from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.kev import real_cwe

log = logging.getLogger(__name__)

SOURCE = "cvelist"

# Highest CVSS version first.
CVSS_KEYS = (
    ("cvssV4_0", "4.0"),
    ("cvssV3_1", "3.1"),
    ("cvssV3_0", "3.0"),
    ("cvssV2_0", "2.0"),
)
_SPLIT = re.compile(r"(?<!\\):")


def _dicts(items: object) -> list[dict]:
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def _best_cvss(container: dict) -> dict | None:
    metrics = _dicts(container.get("metrics"))
    for key, version in CVSS_KEYS:
        for m in metrics:
            body = m.get(key)
            if isinstance(body, dict) and isinstance(
                body.get("baseScore"), (int, float)
            ):
                out = {"cvss_score": float(body["baseScore"]), "cvss_version": version}
                if body.get("vectorString"):
                    out["cvss_vector"] = body["vectorString"]
                if body.get("baseSeverity"):
                    out["severity"] = body["baseSeverity"]
                return out
    return None


def _cwes(container: dict) -> list[str]:
    found: list[str] = []
    for pt in _dicts(container.get("problemTypes")):
        for d in _dicts(pt.get("descriptions")):
            cwe = real_cwe(d.get("cweId"))
            if cwe is None:
                m = re.match(r"(CWE-\d+)\b", str(d.get("description", "")))
                cwe = m.group(1) if m else None
            if cwe and cwe not in found:
                found.append(cwe)
    return found


def parse_cpe(cpe: object) -> tuple[str, str, str] | None:
    """`cpe:2.3:<part>:<vendor>:<product>:<version>:...` -> (vendor, product, version)."""
    if not isinstance(cpe, str):
        return None
    parts = _SPLIT.split(cpe)
    if len(parts) < 6 or parts[0] != "cpe" or parts[1] != "2.3":
        return None
    vendor, product, version = parts[3], parts[4], parts[5]
    if vendor in ("*", "-", "") or product in ("*", "-", ""):
        return None
    return vendor, product, version


def parse_cve_records(paths: Mapping[str, Path]) -> tuple[GraphBatch, int]:
    """Parse each CVE record in isolation: a malformed one is logged (with its CVE id),
    counted and skipped. Returns ``(merged batch, number of records that failed)``."""
    batch = GraphBatch()
    failed = 0
    for cid, path in paths.items():
        try:
            batch.extend(parse_cve_record(path))
        except Exception as e:  # noqa: BLE001  any parse error must not abort the ingest
            failed += 1
            log.warning(
                "cve %s: unparseable record skipped (%s: %s)", cid, type(e).__name__, e
            )
    return batch, failed


def parse_cve_record(path: Path) -> GraphBatch:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    batch = GraphBatch()
    meta = rec.get("cveMetadata") if isinstance(rec, dict) else None
    cve = meta.get("cveId") if isinstance(meta, dict) else None
    if not isinstance(cve, str) or not cve:
        return batch
    containers = rec.get("containers") or {}
    cna = containers.get("cna") if isinstance(containers.get("cna"), dict) else {}
    adps = _dicts(containers.get("adp"))
    # CISA-ADP first so its data wins over other ADPs when the CNA has none.
    adps.sort(
        key=lambda a: (a.get("providerMetadata") or {}).get("shortName") != "CISA-ADP"
    )
    sources = [cna, *adps]

    props: dict = {}
    for d in _dicts(cna.get("descriptions")):
        if d.get("lang", "en").startswith("en") and d.get("value"):
            props["description"] = d["value"]
            break
    if meta.get("datePublished"):
        props["published"] = meta["datePublished"]
    for src in sources:
        cvss = _best_cvss(src)
        if cvss:
            props.update(cvss)
            break
    batch.nodes.append(NodeRow("Vulnerability", cve, props))

    seen_nodes: set[tuple[str, str]] = set()

    def add_node(label: str, uid: str, p: dict) -> None:
        if (label, uid) not in seen_nodes:
            seen_nodes.add((label, uid))
            batch.nodes.append(NodeRow(label, uid, p))

    cwes: list[str] = []
    for src in sources:
        for cwe in _cwes(src):
            if cwe not in cwes:
                cwes.append(cwe)
    for cwe in cwes:
        add_node("Weakness", cwe, {})
        batch.edges.append(
            EdgeRow("HAS_WEAKNESS", ("Vulnerability", cve), ("Weakness", cwe), SOURCE)
        )

    versions: dict[tuple[str, str], set[str]] = {}
    for src in sources:
        for aff in _dicts(src.get("affected")):
            cpes = aff.get("cpes")
            for cpe in cpes if isinstance(cpes, list) else []:
                parsed = parse_cpe(cpe)
                if parsed is None:
                    continue
                vendor, product, version = parsed
                vs = versions.setdefault((vendor, product), set())
                if version not in ("*", "-", ""):
                    vs.add(version)
    for (vendor, product), vers in versions.items():
        puid = f"cpe:{vendor}:{product}"
        vuid = f"vendor:{vendor}"
        add_node("Product", puid, {"name": f"{vendor} {product}"})
        add_node("Vendor", vuid, {"name": vendor})
        batch.edges.append(
            EdgeRow("MADE_BY", ("Product", puid), ("Vendor", vuid), SOURCE)
        )
        batch.edges.append(
            EdgeRow(
                "AFFECTS",
                ("Vulnerability", cve),
                ("Product", puid),
                SOURCE,
                {"versions": sorted(vers)},
            )
        )
    return batch
