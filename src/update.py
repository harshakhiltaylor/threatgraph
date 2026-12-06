"""Incremental update (``tg update``): new KEV/CVE/EPSS data, new advisories, stale reports.

Steps: (1) reload KEV, its CVE records and EPSS (idempotent: an unchanged edge keeps its
``updated_at``); (2) discover advisories whose ``doc:<id>`` is absent, then corpus and
extraction for those only; (3) mark level-0 communities ``stale`` when a member is an
endpoint of an edge with ``updated_at >= run start`` and propagate to ancestors via
``PARENT_OF``; (4) ``generate_reports`` (only missing or stale communities); (5) embed what
is missing; finally drop the ``tg_ppr`` projection. It never re-runs Leiden: a full
re-cluster is ``tg enrich``.

Offline mode (``offline_paths``) never touches the network. Keys: ``kev``, ``epss`` (files),
``cve`` (directory of CVE records) and ``advisories`` (directory of ``aa<yy>-<nnn><x>.html``
files); a missing key skips that stage, so without ``advisories`` no discovery happens.

``stale_communities`` counts the communities the report step will regenerate: size >=
``min_size`` and stale or report-less. Stale communities below ``min_size`` stay flagged
but cannot get a report, so counting them would break
``reports_regenerated == stale_communities``.
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.corpus import cisa
from src.corpus.chunk import run_corpus
from src.extract.models import ChunkExtraction
from src.extract.pipeline import run_extraction
from src.extract.technique_linker import LinkDecision
from src.graph.embeddings import embed_nodes
from src.graph.projections import drop_projection
from src.graph.reports import (
    _MIN_SIZE,
    _embed_reported_communities,
    fake_enrich_llm,
    generate_reports,
)
from src.graphmodel import GraphBatch
from src.ingest.cve import parse_cve_record
from src.ingest.download import download_source, fetch_epss
from src.ingest.epss import parse_epss
from src.ingest.kev import parse_kev, resolve_kev_products
from src.ingest.loader import load_batch
from src.ingest.pipeline import OFFLINE_FILES, _cve_paths
from src.llm import FakeLLM
from src.schema import VECTOR_LABELS

if TYPE_CHECKING:
    from src.config import Settings
    from src.db import GraphDB
    from src.embed import Embedder
    from src.llm import LLM

log = logging.getLogger(__name__)

_AA_ID = re.compile(r"^AA\d{2}-\d{3}[A-Z]$")


@dataclass
class UpdateStats:
    new_kev: int = 0
    new_docs: int = 0
    stale_communities: int = 0
    reports_regenerated: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def fake_update_llm() -> FakeLLM:
    """Deterministic stand-in for ``tg update --fake``: extracts nothing, placeholder reports."""
    responses = dict(fake_enrich_llm().responses)
    responses["ChunkExtraction"] = ChunkExtraction(entities=[], relations=[], behaviors=[])
    responses["LinkDecision"] = LinkDecision()
    return FakeLLM(responses)


def offline_update_paths(directory: Path) -> dict[str, Path]:
    """``offline_paths`` for ``run_update`` from a directory: the ``OFFLINE_FILES`` names for
    ``kev`` and ``epss``, the directory itself for ``cve``, and an ``advisories/``
    subdirectory when present."""
    directory = Path(directory)
    out: dict[str, Path] = {"cve": directory}
    for key in ("kev", "epss"):
        if (directory / OFFLINE_FILES[key]).is_file():
            out[key] = directory / OFFLINE_FILES[key]
    if (directory / "advisories").is_dir():
        out["advisories"] = directory / "advisories"
    return out


def _kev_uids(db: GraphDB) -> set[str]:
    return {r["uid"] for r in db.run("MATCH (v:Vulnerability {in_kev: true}) RETURN v.uid AS uid")}


def _reload_sources(settings: Settings, db: GraphDB, offline: dict[str, Path] | None) -> None:
    """Step 1: KEV, the CVE records of its CVEs, and EPSS (nodes first, then edges)."""
    kev_path = offline.get("kev") if offline is not None else download_source("kev", settings, force=True)
    if kev_path is None:
        log.warning("update: no KEV file; KEV stage skipped")
    else:
        kev = parse_kev(kev_path)
        ids = sorted({n.uid for n in kev.nodes if n.label == "Vulnerability"})
        cve = GraphBatch()
        for path in _cve_paths(ids, settings, offline).values():
            cve.extend(parse_cve_record(path))
        stages = [cve, resolve_kev_products(kev, cve)]
        load_batch(db, GraphBatch([n for b in stages for n in b.nodes], []))
        load_batch(db, GraphBatch([], [e for b in stages for e in b.edges]))
    vulns = [r["uid"] for r in db.run("MATCH (v:Vulnerability) RETURN v.uid AS uid ORDER BY uid")]
    if offline is not None:
        epss_path = offline.get("epss")
    else:
        epss_path = fetch_epss(vulns, settings) if vulns else None  # same-day file is overwritten
    if epss_path is not None:
        known = set(vulns)
        epss = parse_epss(epss_path)
        epss.nodes = [n for n in epss.nodes if n.uid in known]
        load_batch(db, epss)


def _new_advisory_urls(settings: Settings, db: GraphDB, offline: dict[str, Path] | None) -> list[str]:
    """Advisory URLs whose ``doc:<id>`` is not in the graph. Offline, only ``advisories`` files
    are considered (copied into the raw cache, so nothing is fetched)."""
    existing = {r["uid"] for r in db.run("MATCH (d:Document) RETURN d.uid AS uid")}
    if offline is None:
        urls = cisa.discover_advisories(settings, settings.max_advisories)
        return [u for u in urls if f"doc:{cisa._doc_id(u)}" not in existing]
    directory = offline.get("advisories")
    urls: list[str] = []
    if directory is None:
        return urls
    for f in sorted(Path(directory).glob("*.html")):
        doc_id = f.stem.upper()
        if not _AA_ID.match(doc_id):
            log.warning("update: %s is not named like an AA advisory; skipped", f.name)
            continue
        if f"doc:{doc_id}" in existing:
            continue
        cache = settings.data_dir / "raw" / "cisa" / f"{doc_id.lower()}.html"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, cache)
        urls.append(f"{cisa.BASE}/{doc_id.lower()}")
    return urls


_MARK_STALE = """
MATCH (c:Community {level: 0})<-[:IN_COMMUNITY]-(m)-[r]-()
WHERE type(r) <> 'IN_COMMUNITY' AND r.updated_at >= $start
WITH DISTINCT c
SET c.stale = true
RETURN collect(c.uid) AS uids
"""

_MARK_ANCESTORS = """
MATCH (p:Community)-[:PARENT_OF*1..]->(c:Community)
WHERE c.uid IN $uids
WITH DISTINCT p
SET p.stale = true
RETURN count(p) AS n
"""


def mark_stale(db: GraphDB, start) -> int:
    """Flag level-0 communities with a member on an edge written at or after ``start``, and
    their ancestors. Returns the number flagged by this call."""
    uids = db.run(_MARK_STALE, start=start)[0]["uids"]
    ancestors = db.run(_MARK_ANCESTORS, uids=uids)[0]["n"] if uids else 0
    return len(uids) + ancestors


def run_update(
    settings: Settings,
    db: GraphDB,
    llm: LLM,
    embedder: Embedder,
    *,
    offline_paths: dict[str, Path] | None = None,
    mark_done: bool = True,
) -> UpdateStats:
    start = db.run("RETURN datetime() AS t")[0]["t"]
    st = UpdateStats()

    kev_before = _kev_uids(db)
    _reload_sources(settings, db, offline_paths)
    st.new_kev = len(_kev_uids(db) - kev_before)

    urls = _new_advisory_urls(settings, db, offline_paths)
    if urls:
        res = run_corpus(settings, db, embedder, urls=urls)
        st.new_docs = res["documents"]
        run_extraction(
            settings,
            db,
            llm,
            embedder,
            doc_uids=[f"doc:{cisa._doc_id(u)}" for u in urls],
            mark_done=mark_done,
        )

    flagged = mark_stale(db, start)
    st.stale_communities = db.run(
        "MATCH (c:Community) WHERE c.size >= $min AND (c.title IS NULL OR c.stale = true) "
        "RETURN count(c) AS n",
        min=_MIN_SIZE,
    )[0]["n"]
    log.info("update: %d communities flagged, %d due a report", flagged, st.stale_communities)
    st.reports_regenerated = generate_reports(db, llm, settings, min_size=_MIN_SIZE)

    _embed_reported_communities(db, embedder)
    embed_nodes(db, embedder, [x for x in VECTOR_LABELS if x != "Community"], only_missing=True)
    drop_projection(db)  # the tg_ppr projection predates this run's graph changes
    return st
