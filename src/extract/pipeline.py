"""Document-at-a-time extraction: extract chunks, resolve, link behaviours, write, evaluate.

Each document is written as one batch and then stamped with ``extracted_at``, so an
interrupted run resumes where it stopped. ``extraction_eval.json`` scores the technique
set of every extracted document with gold (llm-linked techniques plus regex MENTIONS).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from src.corpus.chunk import Chunk
from src.eval.metrics import PRF, prf_from_counts, set_prf
from src.extract.extractor import ExtractionStats, extract_chunks
from src.extract.models import ChunkExtraction
from src.extract.resolver import INDEXED_LABELS, AliasIndex, EntityResolver
from src.extract.technique_linker import LinkedBehavior, TechniqueLinker
from src.extract.writer import extraction_batch
from src.graph.embeddings import embed_nodes
from src.graphmodel import EdgeRow, GraphBatch
from src.ingest.aliases import normalize_name
from src.ingest.loader import load_batch
from src.llm import LLMFailure

if TYPE_CHECKING:
    from src.config import Settings
    from src.db import GraphDB
    from src.embed import Embedder
    from src.llm import LLM

log = logging.getLogger(__name__)

# Boilerplate sections (trademarks, disclaimers, reference lists, contact details...) are not
# sent to the LLM; their regex MENTIONS already exist. Anchored at the heading start so that
# e.g. "Appendix: ... Additional Resources for Top Exploited Vulnerabilities" is kept.
SKIP_HEADINGS = re.compile(
    r"^\s*(?:(?:additional|further|cisa online|registered|incident reporting)\s+)?"
    r"(?:trademark|disclaimer|acknowledg|references?\b|resources\b|contact|revisions?\b"
    r"|about this|purpose\b)",
    re.IGNORECASE,
)
PROGRESS_EVERY = 10
EVAL_FILE = "extraction_eval.json"
NEW_NODE_EMBED_LABELS = ["ThreatActor", "Software"]
VARIANTS = ("combined", "regex_only", "llm_only")

_DOCS_Q = """
MATCH (d:Document)
RETURN d.uid AS uid, d.title AS title, d.published AS published,
       d.extracted_at AS extracted_at, d.gold_techniques AS gold
"""
_CHUNKS_Q = """
MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk) WHERE d.uid IN $docs
RETURN c.uid AS uid, d.uid AS doc_uid, c.position AS position, c.heading AS heading,
       c.text AS text, c.token_count AS token_count
ORDER BY c.position
"""
_MENTION_COUNTS_Q = """
MATCH (d:Document {uid: $doc})-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(n)
WHERE n:ThreatActor OR n:Campaign
RETURN CASE WHEN n:ThreatActor THEN 'ThreatActor' ELSE 'Campaign' END AS label,
       n.uid AS uid, count(*) AS c
"""
_EVAL_Q = """
MATCH (d:Document) WHERE d.extracted_at IS NOT NULL
OPTIONAL MATCH (d)-[:HAS_CHUNK]->(:Chunk)-[m:MENTIONS]->(t:Technique)
WHERE 'regex' IN m.sources
RETURN d.uid AS uid, d.llm_techniques AS llm, collect(DISTINCT t.uid) AS regex
"""


def pick_describes(counts: dict[tuple[str, str], int]) -> tuple[str, str] | None:
    """The (label, uid) with the most mentions; ties go to the smallest uid."""
    if not counts:
        return None
    return min(counts, key=lambda k: (-counts[k], k[1]))


def _doc_id(doc_uid: str) -> str:
    return doc_uid.removeprefix("doc:")


def _load_gold(settings: Settings, docs: list[dict]) -> tuple[dict[str, set], dict[str, set]]:
    """``(gold, literal)`` keyed by doc uid. Gold comes from ``gold_techniques.json`` (revoked
    IDs remapped), else from the Document nodes; ``literal`` from ``gold_text_ids.json``."""
    processed = settings.data_dir / "processed"
    gold_path, text_path = processed / "gold_techniques.json", processed / "gold_text_ids.json"
    if gold_path.exists():
        raw = json.loads(gold_path.read_text(encoding="utf-8"))
        gold = {f"doc:{k}": set(v) for k, v in raw.items()}
    else:
        gold = {d["uid"]: set(d["gold"] or []) for d in docs}
    literal: dict[str, set] = {}
    if text_path.exists():
        raw = json.loads(text_path.read_text(encoding="utf-8"))
        literal = {f"doc:{k}": set(v) for k, v in raw.items()}
    return gold, literal


def _order_docs(docs: list[dict], gold: dict[str, set]) -> list[dict]:
    """Documents with gold first, newest first within each group."""
    docs = sorted(docs, key=lambda d: d["uid"])
    docs.sort(key=lambda d: d["published"] or "", reverse=True)
    docs.sort(key=lambda d: not gold.get(d["uid"]))
    return docs


def _calls(llm: LLM) -> int:
    tr = getattr(llm, "tracker", None)
    return (tr.calls + tr.cache_hits) if tr is not None else 0


def _fmt_s(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def _write_describes(db: GraphDB, doc_uid: str) -> None:
    counts = {(r["label"], r["uid"]): r["c"] for r in db.run(_MENTION_COUNTS_Q, doc=doc_uid)}
    db.run("MATCH (:Document {uid: $doc})-[r:DESCRIBES]->() DELETE r", doc=doc_uid)
    best = pick_describes(counts)
    if best is not None:
        edge = EdgeRow("DESCRIBES", ("Document", doc_uid), best, "derived")
        load_batch(db, GraphBatch([], [edge]))


def _prf_dict(p: PRF, recall_nonliteral: float | None) -> dict:
    return {
        "precision": p.precision, "recall": p.recall, "f1": p.f1,
        "tp": p.tp, "fp": p.fp, "fn": p.fn, "recall_nonliteral": recall_nonliteral,
    }  # fmt: skip


def evaluate(
    db: GraphDB, settings: Settings, stats: ExtractionStats | None = None, graph: dict | None = None
) -> dict:
    """Score every extracted document with non-empty gold; write ``extraction_eval.json``."""
    docs = db.run(_DOCS_Q)
    gold, literal = _load_gold(settings, docs)
    rows = db.run(_EVAL_Q)
    per_doc: dict[str, dict] = {}
    totals = {v: Counter() for v in VARIANTS}
    for r in sorted(rows, key=lambda r: r["uid"]):
        g = gold.get(r["uid"], set())
        if not g:
            continue
        llm_set, regex_set = set(r["llm"] or []), set(r["regex"] or [])
        nonlit = g - literal.get(r["uid"], set())
        preds = {"combined": llm_set | regex_set, "regex_only": regex_set, "llm_only": llm_set}
        entry: dict = {"gold": len(g), "gold_nonliteral": len(nonlit)}
        for v, pred in preds.items():
            p = set_prf(pred, g)
            nl_tp = len(pred & nonlit)
            entry[v] = _prf_dict(p, nl_tp / len(nonlit) if nonlit else None)
            totals[v].update(tp=p.tp, fp=p.fp, fn=p.fn, nl_tp=nl_tp, nl=len(nonlit))
        per_doc[_doc_id(r["uid"])] = entry

    micro, macro = {}, {}
    for v in VARIANTS:
        t = totals[v]
        micro[v] = _prf_dict(
            prf_from_counts(t["tp"], t["fp"], t["fn"]), t["nl_tp"] / t["nl"] if t["nl"] else None
        )
        entries = [e[v] for e in per_doc.values()]
        nls = [e["recall_nonliteral"] for e in entries if e["recall_nonliteral"] is not None]

        def mean(xs: list[float]) -> float | None:
            return sum(xs) / len(xs) if xs else None

        macro[v] = {
            "precision": mean([e["precision"] for e in entries]),
            "recall": mean([e["recall"] for e in entries]),
            "f1": mean([e["f1"] for e in entries]),
            "recall_nonliteral": mean(nls),
        }
    out = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": settings.model_for("extract"),
        "docs_extracted": len(rows),
        "docs_evaluated": len(per_doc),
        "micro": micro,
        "macro": macro,
        "per_doc": per_doc,
        "stats": stats.as_dict() if stats is not None else None,
        "graph": graph,
    }
    path = settings.data_dir / "processed" / EVAL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    return out


def graph_summary(db: GraphDB) -> dict:
    """LLM-created nodes per label and LLM-sourced edges per type in the whole graph."""
    nodes = db.run(
        "MATCH (n) WHERE n.extracted = true RETURN labels(n)[0] AS k, count(n) AS c ORDER BY k"
    )
    edges = db.run(
        "MATCH ()-[r]->() WHERE 'llm' IN r.sources RETURN type(r) AS k, count(r) AS c ORDER BY k"
    )
    return {
        "extracted_nodes": {r["k"]: r["c"] for r in nodes},
        "llm_edges": {r["k"]: r["c"] for r in edges},
    }


def run_extraction(
    settings: Settings,
    db: GraphDB,
    llm: LLM,
    embedder: Embedder,
    *,
    doc_uids: list[str] | None = None,
    limit: int | None = None,
    redo: bool = False,
) -> ExtractionStats:
    """Extract, resolve, link and write one document at a time.

    ``limit`` counts documents. Documents with gold come first (newest first), then the rest.
    Documents with ``extracted_at`` are skipped unless ``doc_uids`` names them or ``redo``.
    A failed chunk (``LLMFailure``) is counted in ``stats.failed`` and the run continues.
    """
    st = ExtractionStats()
    t_start = time.perf_counter()
    docs = db.run(_DOCS_Q)
    gold, _ = _load_gold(settings, docs)
    ordered = _order_docs(docs, gold)
    if doc_uids is not None:
        wanted = set(doc_uids)
        selected = [d for d in ordered if d["uid"] in wanted]
    elif redo:
        selected = ordered
    else:
        selected = [d for d in ordered if not d["extracted_at"]]
    if limit is not None:
        selected = selected[:limit]

    chunks: dict[str, list[Chunk]] = {d["uid"]: [] for d in selected}
    for r in db.run(_CHUNKS_Q, docs=list(chunks)):
        chunks[r["doc_uid"]].append(
            Chunk(
                uid=r["uid"],
                doc_uid=r["doc_uid"],
                position=r["position"],
                heading=r["heading"] or "",
                text=r["text"] or "",
                token_count=r["token_count"] or 0,
            )
        )
    plan: list[tuple[dict, list[Chunk]]] = []
    for d in selected:
        todo = [c for c in chunks[d["uid"]] if not SKIP_HEADINGS.search(c.heading)]
        st.skipped_boilerplate += len(chunks[d["uid"]]) - len(todo)
        plan.append((d, todo))
    st.chunks_total = sum(len(todo) for _, todo in plan)
    log.info(
        "extracting %d documents, %d chunks (%d boilerplate skipped)",
        len(plan), st.chunks_total, st.skipped_boilerplate,
    )  # fmt: skip

    index = AliasIndex.from_db(db)
    resolver = EntityResolver(db, embedder, llm, settings, index)
    linker = TechniqueLinker(db, embedder, llm, settings)
    tech_names = frozenset(
        k
        for r in db.run("MATCH (t:Technique) RETURN t.name AS name")
        if (k := normalize_name(r["name"] or ""))
    )

    done = 0
    for d, todo in plan:
        title = d["title"] or ""
        results: dict[str, ChunkExtraction] = {}
        for c in todo:
            t0 = time.perf_counter()
            r = extract_chunks(llm, [(c, title)], settings, stats=st)[c.uid]
            st.extract_seconds += time.perf_counter() - t0
            done += 1
            if isinstance(r, LLMFailure):
                st.failed += 1
                st.failed_reasons[r.reason] += 1
                log.warning("chunk %s failed: %s", c.uid, r)
            else:
                st.chunks_ok += 1
                results[c.uid] = r
            if done % PROGRESS_EVERY == 0 or done == st.chunks_total:
                elapsed = time.perf_counter() - t_start
                avg = elapsed / done
                log.info(
                    "chunks %d/%d  avg %.1fs/chunk (extract %.1fs)  ETA %s",
                    done, st.chunks_total, avg, st.extract_seconds / done,
                    _fmt_s(avg * (st.chunks_total - done)),
                )  # fmt: skip

        behaviors = [b for c in todo if c.uid in results for b in results[c.uid].behaviors]
        t0, calls0 = time.perf_counter(), _calls(llm)
        linked_all = linker.link(behaviors)
        st.link_seconds += time.perf_counter() - t0
        st.link_calls += _calls(llm) - calls0
        st.behaviors += len(behaviors)
        if len(linked_all) != len(behaviors):
            log.error("linker returned %d items for %d behaviours", len(linked_all), len(behaviors))
            linked_all = [LinkedBehavior(b, [], "length_mismatch") for b in behaviors]

        batch, predicted, i = GraphBatch(), set(), 0
        for c in todo:
            ex = results.get(c.uid)
            if ex is None:
                continue
            linked = linked_all[i : i + len(ex.behaviors)]
            i += len(ex.behaviors)
            predicted.update(t for lb in linked for t in lb.technique_uids)
            batch.extend(
                extraction_batch(
                    c, ex, resolver.resolve, linked, stats=st, technique_names=tech_names
                )
            )
        load_batch(db, batch)
        for n in batch.nodes:  # later documents resolve to nodes created here
            if n.props.get("extracted") and n.label in INDEXED_LABELS and not index.has(n.label, n.uid):
                index.add(n.label, n.uid, n.props.get("name", ""))
        _write_describes(db, d["uid"])
        db.run(
            "MATCH (d:Document {uid: $uid}) SET d.extracted_at = $ts, d.llm_techniques = $techs",
            uid=d["uid"],
            ts=datetime.now(UTC).isoformat(timespec="seconds"),
            techs=sorted(predicted),
        )
        st.docs += 1

    embed_nodes(db, embedder, NEW_NODE_EMBED_LABELS, only_missing=True)
    st.seconds = time.perf_counter() - t_start
    log.info("extraction done: %s", st.summary())
    log.info("resolver: %s", dict(resolver.stats))
    evaluate(db, settings, st, graph_summary(db))
    return st
