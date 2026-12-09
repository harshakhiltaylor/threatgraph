"""Backbone ingest: ATT&CK, MISP, KEV, CVE records, CWE, CAPEC, CTID, EPSS, inventory.

Sources are parsed in the order above, but loaded in two phases: every stage's
nodes first, then every stage's edges. The loader MATCHes both edge endpoints,
and several edges cross stages (CWE -> CAPEC AttackPattern, CAPEC/CTID ->
ATT&CK Technique, CTID -> KEV Vulnerability), so a per-stage load would drop
them. EPSS scores every Vulnerability in the graph after the node phase; the
synthetic inventory runs last because it reads Products from the graph.

Offline mode (``offline_paths``) uses only the given files and makes no network
call; a missing key skips that stage. Keys: ``attack, misp_actors, kev, cwe,
capec, ctid_kev, epss`` (files) and ``cve`` (a directory holding
``cve_<CVE-ID>.json`` or ``<CVE-ID>.json`` records). ``offline_paths_from_dir``
builds that mapping from a directory using the ``OFFLINE_FILES`` names.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import pycountry

from src.graphmodel import SECTORS, GraphBatch, NodeRow
from src.ingest.aliases import misp_enrichment, parse_misp_actors
from src.ingest.attack import parse_attack, revoked_map, save_revoked_map
from src.ingest.ctid import parse_ctid_kev
from src.ingest.cve import parse_cve_records
from src.ingest.cwe_capec import parse_capec, parse_cwe, unmapped_ids
from src.ingest.download import (
    SOURCES,
    download_source,
    fetch_cve_records,
    fetch_epss,
    latest_raw,
)
from src.ingest.epss import parse_epss
from src.ingest.inventory import generate_inventory
from src.ingest.kev import parse_kev, resolve_kev_products
from src.ingest.loader import load_batch
from src.schema import REL_TYPES, apply_schema

if TYPE_CHECKING:
    from src.config import Settings
    from src.db import GraphDB

log = logging.getLogger(__name__)

# File names expected in an ``--offline-dir`` (the names of the test fixtures).
OFFLINE_FILES: dict[str, str] = {
    "attack": "attack_mini.json",
    "misp_actors": "misp_actors_mini.json",
    "kev": "kev_mini.json",
    "cwe": "cwe_mini.xml",
    "capec": "capec_mini.xml",
    "ctid_kev": "ctid_kev_mini.json",
    "epss": "epss_mini.json",
}

_PRODUCTS_Q = """
MATCH (p:Product)
OPTIONAL MATCH (v:Vulnerability)-[r:AFFECTS]->(p)
RETURN p.uid AS uid, coalesce(p.name, p.uid) AS name,
       count(DISTINCT CASE WHEN v.in_kev = true THEN v END) AS kev_cve_count,
       collect(r.versions) AS versions
ORDER BY uid
"""


def offline_paths_from_dir(directory: Path) -> dict[str, Path]:
    """Map source keys to the ``OFFLINE_FILES`` present in ``directory``; ``cve`` is the directory."""
    directory = Path(directory)
    out: dict[str, Path] = {}
    for key, name in OFFLINE_FILES.items():
        if (directory / name).is_file():
            out[key] = directory / name
        else:
            log.warning(
                "offline dir %s has no %s; stage %r skipped", directory, name, key
            )
    out["cve"] = directory
    return out


def reference_nodes() -> GraphBatch:
    """Every SECTORS entry as a Sector and every pycountry country as a Country."""
    nodes = [NodeRow("Sector", f"sector:{k}", {"name": v}) for k, v in SECTORS.items()]
    nodes += [
        NodeRow("Country", f"country:{c.alpha_2}", {"name": c.name})
        for c in pycountry.countries
    ]
    return GraphBatch(nodes, [])


def seed_reference_nodes(db: GraphDB) -> dict[str, int]:
    """MERGE the Sector and Country reference nodes (idempotent)."""
    return load_batch(db, reference_nodes())


def _source(
    name: str, settings: Settings, offline: dict[str, Path] | None
) -> Path | None:
    if offline is not None:
        path = offline.get(name)
        if path is None:
            log.warning("offline: no path for %r; stage skipped", name)
        return path
    try:
        path = latest_raw(name, settings)
    except FileNotFoundError:
        return download_source(name, settings)
    # Cached files are named from the SOURCES URL; the ATT&CK name carries its version,
    # so a cache of another version (or a stale URL) is not reused.
    expected = Path(
        urlparse(SOURCES[name].format(version=settings.attack_version)).path
    ).name
    return path if path.name == expected else download_source(name, settings)


def _cve_paths(
    ids: list[str], settings: Settings, offline: dict[str, Path] | None
) -> dict[str, Path]:
    if offline is None:
        return fetch_cve_records(ids, settings)
    directory = offline.get("cve")
    out: dict[str, Path] = {}
    if directory is None:
        log.warning("offline: no CVE record directory; CVE records skipped")
        return out
    for cve in ids:
        for name in (f"cve_{cve}.json", f"{cve}.json"):
            if (Path(directory) / name).is_file():
                out[cve] = Path(directory) / name
                break
    return out


cve_paths = _cve_paths


def _tally(
    counts: dict[str, int],
    nodes: dict[str, set[str]],
    batch: GraphBatch,
    loaded: dict[str, int],
) -> None:
    """Record distinct node uids per label and add written relationship counts."""
    for n in batch.nodes:
        nodes.setdefault(n.label, set()).add(n.uid)
    for k, v in loaded.items():
        if k in REL_TYPES:
            counts[k] = counts.get(k, 0) + v


def run_ingest(
    settings: Settings, db: GraphDB, *, offline_paths: dict[str, Path] | None = None
) -> dict[str, int]:
    """Build the backbone graph. Returns distinct nodes per label loaded and
    relationships per type actually written (edges to absent nodes are not counted)."""
    offline = offline_paths
    edge_counts: dict[str, int] = {}
    node_uids: dict[str, set[str]] = {}

    def load(batch: GraphBatch) -> None:
        _tally(edge_counts, node_uids, batch, load_batch(db, batch))

    # 1. schema + reference nodes
    apply_schema(db, settings.embed_dim)
    seed = reference_nodes()
    load(seed)
    log.info(
        "seeded %d sectors, %d countries", len(SECTORS), len(seed.nodes) - len(SECTORS)
    )

    stages: list[GraphBatch] = []

    # 2. ATT&CK + revoked map
    attack = GraphBatch()
    revoked: dict[str, str] = {}
    if (p := _source("attack", settings, offline)) is not None:
        attack = parse_attack(p, settings.attack_version)
        revoked = revoked_map(p)
        save_revoked_map(revoked, settings)
        log.info("attack: %s; %d revoked ids", attack.counts(), len(revoked))
    stages.append(attack)
    techniques = {n.uid for n in attack.nodes if n.label == "Technique"}

    # 3. MISP
    if (p := _source("misp_actors", settings, offline)) is not None:
        misp = misp_enrichment(parse_misp_actors(p), attack)
        log.info("misp: %s", misp.counts())
        stages.append(misp)

    # 4. KEV
    kev = GraphBatch()
    if (p := _source("kev", settings, offline)) is not None:
        kev = parse_kev(p)
        log.info("kev: %s", kev.counts())

    # 5. CVE records for KEV CVEs, then KEV product resolution
    kev_ids = sorted({n.uid for n in kev.nodes if n.label == "Vulnerability"})
    paths = _cve_paths(kev_ids, settings, offline)
    cve, cve_failed = parse_cve_records(
        {cid: paths[cid] for cid in kev_ids if cid in paths}
    )
    log.info(
        "cve records: %d of %d KEV CVEs (%d unparseable); %s",
        len(paths),
        len(kev_ids),
        cve_failed,
        cve.counts(),
    )
    stages.append(cve)
    stages.append(resolve_kev_products(kev, cve))

    # 6. CWE
    if (p := _source("cwe", settings, offline)) is not None:
        cwe = parse_cwe(p)
        log.info("cwe: %s", cwe.counts())
        stages.append(cwe)

    # 7. CAPEC (revoked technique ids remapped)
    if (p := _source("capec", settings, offline)) is not None:
        capec = parse_capec(p, revoked)
        log.info(
            "capec: %s; %d MAPS_TO targets not in ATT&CK",
            capec.counts(), len(unmapped_ids(capec, techniques)),
        )  # fmt: skip
        stages.append(capec)

    # 8. CTID KEV -> ATT&CK
    if (p := _source("ctid_kev", settings, offline)) is not None:
        ctid = parse_ctid_kev(p, revoked)
        known_cves = set(kev_ids)
        missing_cves = {e.src[1] for e in ctid.edges if e.src[1] not in known_cves}
        log.info(
            "ctid: %s; %d technique ids not in ATT&CK, %d CVEs not in KEV",
            ctid.counts(), len(unmapped_ids(ctid, techniques)), len(missing_cves),
        )  # fmt: skip
        stages.append(ctid)

    # Two-phase load: all nodes, then all edges.
    nodes = GraphBatch([n for b in stages for n in b.nodes], [])
    load(nodes)
    edges = GraphBatch([], [e for b in stages for e in b.edges])
    load(edges)
    log.info(
        "backbone loaded: %d node rows, %d edge rows",
        len(nodes.nodes),
        len(edges.edges),
    )

    # 9. EPSS for every Vulnerability in the graph
    vulns = [
        r["uid"]
        for r in db.run("MATCH (v:Vulnerability) RETURN v.uid AS uid ORDER BY uid")
    ]
    epss_path = None
    if offline is not None:
        epss_path = offline.get("epss")
    elif vulns:
        epss_path = fetch_epss(vulns, settings)
    if epss_path is not None:
        known = set(vulns)
        epss = parse_epss(epss_path)
        epss.nodes = [n for n in epss.nodes if n.uid in known]
        load(epss)
        log.info("epss: scored %d of %d vulnerabilities", len(epss.nodes), len(vulns))

    # 10. Synthetic inventory from graph Products
    products = []
    for r in db.run(_PRODUCTS_Q):
        versions = sorted({v for vs in r["versions"] for v in (vs or [])})
        p = {"uid": r["uid"], "name": r["name"], "kev_cve_count": r["kev_cve_count"]}
        if versions:
            p["versions"] = versions
        products.append(p)
    if products:
        inv, rows = generate_inventory(products)
        # The seeded draw depends on the Product list, so a changed list reassigns
        # products and even hostnames. MERGE alone would keep stale assets and RUNS
        # edges (phantom exposure paths); replace the synthetic inventory wholesale.
        db.run("MATCH (a:Asset) WHERE a.synthetic = true DETACH DELETE a")
        load(inv)
        out = settings.data_dir / "processed" / "inventory.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        log.info(
            "inventory: %d assets over %d products -> %s", len(rows), len(products), out
        )
    else:
        log.warning("no products in graph; inventory skipped")

    counts = Counter({label: len(uids) for label, uids in node_uids.items()})
    counts.update(edge_counts)
    return dict(counts)
