from __future__ import annotations

import json
import re
from pathlib import Path

from src.graphmodel import EdgeRow, GraphBatch, NodeRow, slug

SOURCE = "kev"
CWE_RE = re.compile(r"^CWE-\d+$")


def real_cwe(value: object) -> str | None:
    """Return the id if it is a real `CWE-<n>`; None for NVD-CWE-* or junk."""
    return value if isinstance(value, str) and CWE_RE.match(value) else None


def parse_kev(path: Path) -> GraphBatch:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    batch = GraphBatch()
    seen: set[tuple[str, str]] = set()

    def add_node(label: str, uid: str, props: dict) -> None:
        if (label, uid) not in seen:
            seen.add((label, uid))
            batch.nodes.append(NodeRow(label, uid, props))

    for entry in data.get("vulnerabilities", []):
        if not isinstance(entry, dict):
            continue
        cve = entry.get("cveID")
        if not isinstance(cve, str) or not cve:
            continue
        props = {
            "in_kev": True,
            "ransomware_use": entry.get("knownRansomwareCampaignUse") == "Known",
        }
        for key, field in (
            ("dateAdded", "kev_date_added"),
            ("dueDate", "kev_due_date"),
            ("vulnerabilityName", "kev_name"),
            ("requiredAction", "kev_required_action"),
            ("shortDescription", "short_description"),
        ):
            if entry.get(key):
                props[field] = entry[key]
        add_node("Vulnerability", cve, props)

        vendor = entry.get("vendorProject") or ""
        product = entry.get("product") or ""
        vs, ps = slug(vendor), slug(product)
        if vs and ps:
            uid = f"kev:{vs}:{ps}"
            display = f"{vendor} {product}"
            add_node(
                "Product",
                uid,
                {"name": display, "aliases": [display], "unresolved": True},
            )
            batch.edges.append(
                EdgeRow("AFFECTS", ("Vulnerability", cve), ("Product", uid), SOURCE)
            )

        for cwe in entry.get("cwes") or []:
            cwe = real_cwe(cwe)
            if cwe:
                add_node("Weakness", cwe, {})
                batch.edges.append(
                    EdgeRow(
                        "HAS_WEAKNESS",
                        ("Vulnerability", cve),
                        ("Weakness", cwe),
                        SOURCE,
                    )
                )
    return batch


def resolve_kev_products(kev_batch: GraphBatch, cve_batch: GraphBatch) -> GraphBatch:
    """Replace KEV's free-text product handling with CPE products where known.

    Contract: the returned batch is a copy of `kev_batch` (use it INSTEAD of
    `kev_batch`; load `cve_batch` separately). For every CVE that has at least
    one CPE `Product` in `cve_batch` (via AFFECTS), each KEV `AFFECTS` edge is
    re-pointed at the CPE product(s) (`source="kev"`), and the KEV display
    string (the `kev:` product's aliases) is added to each CPE `Product`
    node's `aliases` (the CPE node is emitted with `name` and `aliases`; the
    loader unions aliases on merge). The `kev:` product node and its AFFECTS
    edge are kept only for CVEs with no CPE product.
    """
    cpe_by_cve: dict[str, list[str]] = {}
    cpe_names: dict[str, str] = {}
    for n in cve_batch.nodes:
        if n.label == "Product" and n.uid.startswith("cpe:"):
            cpe_names[n.uid] = n.props.get("name", "")
    for e in cve_batch.edges:
        if (
            e.type == "AFFECTS"
            and e.dst[0] == "Product"
            and e.dst[1].startswith("cpe:")
        ):
            lst = cpe_by_cve.setdefault(e.src[1], [])
            if e.dst[1] not in lst:
                lst.append(e.dst[1])

    kev_products = {n.uid: n for n in kev_batch.nodes if n.label == "Product"}
    out = GraphBatch()
    aliases: dict[str, list[str]] = {}
    used_kev: set[str] = set()
    seen_edges: set[tuple] = set()

    for e in kev_batch.edges:
        if e.type == "AFFECTS" and e.dst[1] in kev_products and e.src[1] in cpe_by_cve:
            display = kev_products[e.dst[1]].props.get("aliases", [])
            for cpe in cpe_by_cve[e.src[1]]:
                lst = aliases.setdefault(cpe, [])
                lst.extend(a for a in display if a not in lst)
                key = (e.src, cpe)
                if key not in seen_edges:
                    seen_edges.add(key)
                    out.edges.append(
                        EdgeRow(
                            "AFFECTS", e.src, ("Product", cpe), SOURCE, dict(e.props)
                        )
                    )
        else:
            if e.type == "AFFECTS" and e.dst[1] in kev_products:
                used_kev.add(e.dst[1])
            out.edges.append(e)

    for n in kev_batch.nodes:
        if n.label == "Product" and n.uid in kev_products and n.uid not in used_kev:
            continue
        out.nodes.append(n)
    for cpe, al in aliases.items():
        props = {"aliases": al}
        if cpe_names.get(cpe):
            props["name"] = cpe_names[cpe]
        out.nodes.append(NodeRow("Product", cpe, props))
    return out
