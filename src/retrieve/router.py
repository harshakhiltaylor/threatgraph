"""Question router: analyse the question, run the retrievers of its route, build the context.

Routes (``QueryAnalysis.qtype``):

- ``ID_LOOKUP``: ``local_context`` over the known IDs (1 hop) + reranked hybrid chunks.
- ``PROFILE``: seeds = linked entities, else the top-3 ``hybrid_entities``; 2-hop
  ``local_context`` + ``actor_profile`` rows of ThreatActor seeds + reranked chunks + the
  seeds' level-0 community reports.
- ``EXPOSURE``: ``exposure`` rows (ThreatActor entities and sector as filters) +
  ``mitigation_coverage`` of the techniques in those rows.
- ``CONNECTION``: ``connection_paths`` between the first two entities; PROFILE if none.
- ``PRIORITIZE``: Personalized PageRank from the seeds (as PROFILE picks them) to
  Mitigation/Technique/Vulnerability nodes + 2-hop local facts + reranked chunks (needed
  for the hybrid-seed gate below, and kept as evidence).
- ``COVERAGE_GAP``: ``coverage_gaps`` for the ThreatActor entities on the platform.
- ``AGGREGATE``: Text2Cypher and hybrid chunks in parallel; rows only when ``ok``, chunks
  always.
- ``GLOBAL``: ``global_search`` points; PROFILE (hybrid-entity seeds when nothing is
  linked) when there are none.
- ``OUT_OF_SCOPE``: nothing is retrieved.

The reported ``route`` is always the analysed qtype; fallbacks show as ``fallback=PROFILE``
in the trace.

Fact order (the graph section is filled in this order). ``Fact`` scores are not on one
scale: template rows are normalised to (0, 1], edge facts can exceed 1. So facts are never
merged by score. Route-primary facts (template rows, PageRank results, connection paths)
come first, in the order their retriever returned them; local-context facts follow, sorted
by score descending (stable).

Chunks: hybrid hits are reranked (top 10) and those scoring below
``settings.min_rerank_score`` are dropped (preflight F2). ``context.empty`` is then simply
``not items``: template rows, points and facts keep a context non-empty on their own.

Hybrid-seed gate (amends F2). Vector search always returns neighbours, so seeds taken
from ``hybrid_entities`` (the question has no linked entity and no ID) say nothing about
relevance. When a route seeded that way (PROFILE, PRIORITIZE, and PROFILE as the GLOBAL
or CONNECTION fallback) keeps no chunk at or above ``min_rerank_score``, every fact
derived from those seeds is dropped and their community reports are not fetched; the
trace says ``hybrid seeds dropped: no chunk >= min_rerank_score``. An off-topic question
thus ends with an empty context. EXPOSURE rows, GLOBAL points, ID routes and routes with
linked entities are not gated.

Failure isolation: a retriever raising ``Neo4jError`` (this includes GDS ``ClientError``)
or ``LLMFailure`` is logged, recorded in the trace as ``"<name> failed: ..."`` (and no
count line for that step), and the route goes on with what it has. Any other exception is
a bug and propagates. Query analysis itself raising ``Neo4jError`` gives a result with
``route="ERROR"``, an empty context noted ``"analysis failed"`` and an ``analyze failed``
trace line. A ``neo4j.exceptions.DriverError`` (e.g. ``ServiceUnavailable``: the database
is down) is not a ``Neo4jError`` and propagates from everywhere.

After the context is built the trace gets
``context items=N graph=a text=b summary=c tokens=t/budget`` (item counts per section,
``approx_tokens`` of the item text).
"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from neo4j.exceptions import Neo4jError

from src.answer.generate import answer_context_budget
from src.answer.names import annotate_row_ids, fetch_names
from src.corpus.chunk import approx_tokens
from src.ids import all_ids, id_kind
from src.llm import LLMFailure
from src.retrieve.context import (
    SECTION_OF,
    SECTIONS,
    Context,
    ContextItem,
    build_context,
)
from src.retrieve.facts import Fact, match_uids, node_text
from src.retrieve.global_search import Point, global_search
from src.retrieve.hybrid import Hit, hybrid_chunks, hybrid_entities
from src.retrieve.local import local_context
from src.retrieve.paths import connection_paths
from src.retrieve.ppr import personalized_pagerank
from src.retrieve.query_analysis import QType, QueryAnalysis, analyze
from src.retrieve.rerank import rerank
from src.retrieve.templates import (
    actor_profile,
    coverage_gaps,
    exposure,
    mitigation_coverage,
    rows_to_facts,
)
from src.retrieve.text2cypher import Text2Cypher

if TYPE_CHECKING:
    from collections.abc import Callable

    from src.config import Settings
    from src.db import GraphDB
    from src.embed import Embedder, Reranker
    from src.llm import LLM

log = logging.getLogger(__name__)

RERANK_TOP_N = 10  # no Settings field for it
SEED_K = 3
PPR_K = 20
PPR_TARGETS = ("Mitigation", "Technique", "Vulnerability")
_CAUGHT = (Neo4jError, LLMFailure)
_TECHNIQUE_RE = re.compile(r"T\d{4}(?:\.\d{3})?")
_PREFIX_UID_RE = re.compile(
    r"(?:ta|sw|camp|cpe|kev|vendor|sector|country|asset|doc|c):\S+"
)
_ERR_MAX = 200

_REPORTS_Q = """
MATCH (c:Community) WHERE c.uid IN $uids AND c.level = 0 AND c.summary IS NOT NULL
RETURN c.uid AS uid, c.title AS title, c.summary AS summary,
       c.findings_json AS findings_json, c.rating AS rating
ORDER BY coalesce(c.rating, 0.0) DESC, uid
"""
_NAMES_Q = f"""
{match_uids("n", "$uids", PPR_TARGETS)}
RETURN n.uid AS uid, n.name AS name, [x IN labels(n) WHERE x IN $targets][0] AS label
"""


@dataclass
class RetrievalResult:
    """``subgraph_uids``: every uid of the fact and row items that made it into the
    context (after budgeting); ``technique_uids``: the Technique uids among them."""

    analysis: QueryAnalysis
    context: Context
    route: str
    trace: list[str]
    subgraph_uids: set[str]
    technique_uids: set[str]
    elapsed_ms: int


@dataclass
class _Bag:
    primary: list[Fact] = field(default_factory=list)
    local: list[Fact] = field(default_factory=list)
    chunks: list[Hit] = field(default_factory=list)
    reports: list[dict] = field(default_factory=list)
    points: list[Point] = field(default_factory=list)
    rows: list[ContextItem] = field(default_factory=list)


def _err(name: str, e: BaseException) -> str:
    msg = " ".join(str(e).split())[:_ERR_MAX]
    return f"{name} failed: {type(e).__name__}: {msg}"


def _guard(fn: Callable[..., Any], *args, **kw) -> tuple[Any, BaseException | None]:
    """``(fn(...), None)``, or ``(None, error)`` for an isolated retriever failure."""
    try:
        return fn(*args, **kw), None
    except _CAUGHT as e:
        return None, e


def _is_uid(s: str) -> bool:
    return id_kind(s) is not None or _PREFIX_UID_RE.fullmatch(s) is not None


def _fmt(value: Any, uids: list[str]) -> str:
    if isinstance(value, dict):
        if isinstance(value.get("uid"), str):
            uids.append(value["uid"])
        return "{" + ", ".join(f"{k}={_fmt(v, uids)}" for k, v in value.items()) + "}"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_fmt(v, uids) for v in value) + "]"
    if isinstance(value, str) and _is_uid(value):
        uids.append(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def row_item(n: int, row: dict) -> ContextItem:
    """Text2Cypher row ``n`` (from 1) as a ``Q<n>`` context item; ``ids`` are the uid-like
    strings (and ``uid`` map values) anywhere in the row."""
    uids: list[str] = []
    text = "cypher: " + "; ".join(f"{k}={_fmt(v, uids)}" for k, v in row.items())
    return ContextItem(f"Q{n}", "row", text, set(uids))


def budget_line(ctx: Context, budget: int) -> str:
    n = dict.fromkeys(SECTIONS, 0)
    for it in ctx.items:
        n[SECTION_OF[it.kind]] += 1
    tokens = sum(approx_tokens(it.text) for it in ctx.items)
    return (
        f"context items={len(ctx.items)} graph={n['graph']} text={n['text']} "
        f"summary={n['summary']} tokens={tokens}/{budget}"
    )


def notes_for(a: QueryAnalysis) -> list[str]:
    """Revoked-ID remaps (question order), then unknown IDs (sorted). A revoked ID whose
    target is missing is reported by its remap note plus ``unknown id <target>``."""
    notes = [f"{u} was revoked → {t}" for u, t in a.remapped.items()]
    notes += [f"unknown id {u}" for u in sorted(a.unknown_ids - set(a.remapped))]
    return notes


class Retriever:
    def __init__(
        self,
        db: GraphDB,
        llm: LLM,
        embedder: Embedder,
        reranker: Reranker,
        resolver,
        settings: Settings,
        revoked: dict[str, str],
    ) -> None:
        self.db = db
        self.llm = llm
        self.embedder = embedder
        self.reranker = reranker
        self.resolver = resolver
        self.settings = settings
        self.revoked = revoked
        self.text2cypher = Text2Cypher(db, llm, settings)
        self._routes: dict[
            QType, Callable[[str, QueryAnalysis, _Bag, list[str]], None]
        ] = {
            QType.ID_LOOKUP: self._id_lookup,
            QType.PROFILE: self._profile,
            QType.EXPOSURE: self._exposure,
            QType.CONNECTION: self._connection,
            QType.PRIORITIZE: self._prioritize,
            QType.COVERAGE_GAP: self._coverage_gap,
            QType.AGGREGATE: self._aggregate,
            QType.GLOBAL: self._global,
        }

    def retrieve(self, question: str) -> RetrievalResult:
        t0 = time.perf_counter()
        try:
            a = analyze(
                question,
                db=self.db,
                resolver=self.resolver,
                llm=self.llm,
                settings=self.settings,
                revoked=self.revoked,
            )
        except Neo4jError as e:  # DriverError (database down) is not caught
            log.warning("query analysis failed: %s", e)
            return RetrievalResult(
                analysis=QueryAnalysis(
                    question=question, qtype=QType.OUT_OF_SCOPE, router_failed=True
                ),
                context=Context(items=[], empty=True, notes=["analysis failed"]),
                route="ERROR",
                trace=["route=ERROR", _err("analyze", e)],
                subgraph_uids=set(),
                technique_uids=set(),
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )
        route = a.qtype.value
        trace = [f"route={route}"]
        if a.router_failed:
            trace.append("router_failed (rule fallback)")
        bag = _Bag()
        handler = self._routes.get(a.qtype)
        if handler is not None:  # OUT_OF_SCOPE retrieves nothing
            handler(question, a, bag, trace)

        facts = bag.primary + sorted(bag.local, key=lambda f: -f.score)
        budget = answer_context_budget(self.settings, question)
        ctx = build_context(
            facts=facts,
            chunks=bag.chunks,
            reports=bag.reports,
            points=bag.points,
            rows=bag.rows,
            budget_tokens=budget,
            notes=notes_for(a),
        )
        self._ground_names(ctx)
        trace.append(budget_line(ctx, budget))
        sub = {u for it in ctx.items if it.kind in ("fact", "row") for u in it.ids}
        return RetrievalResult(
            analysis=a,
            context=ctx,
            route=route,
            trace=trace,
            subgraph_uids=sub,
            technique_uids={u for u in sub if _TECHNIQUE_RE.fullmatch(u)},
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
        )

    def _ground_names(self, ctx: Context) -> None:
        """One batched name lookup for every canonical ID in the context: sets ``ctx.names``
        and writes ``(Name)`` after bare IDs in Text2Cypher rows. Failure leaves the
        context as it was."""
        ids: set[str] = set()
        for it in ctx.items:
            ids |= it.ids | all_ids(it.text)
        try:
            ctx.names = fetch_names(self.db, ids)
        except _CAUGHT as e:
            log.warning("name lookup failed: %s", e)
            return
        for it in ctx.items:
            if it.kind == "row":
                it.text = annotate_row_ids(it.text, ctx.names)

    # -- shared steps ----------------------------------------------------------------------

    def _call(
        self, trace: list[str], name: str, fn: Callable[..., Any], *args, **kw
    ) -> Any:
        """``fn(...)``, or None (logged and traced) for an isolated retriever failure."""
        value, e = _guard(fn, *args, **kw)
        if e is not None:
            log.warning("retriever %s failed: %s", name, e)
            trace.append(_err(name, e))
        return value

    def _chunks(
        self, q: str, bag: _Bag, trace: list[str], hits: list[Hit] | None = None
    ) -> int:
        """Rerank hybrid chunk hits (fetched unless given), keep those at or above
        ``min_rerank_score``; return how many were kept."""
        if hits is None:
            hits = self._call(
                trace, "hybrid_chunks", hybrid_chunks, self.db, self.embedder, q
            )
            if hits is None:  # failure already traced
                return 0
        trace.append(f"hybrid_chunks hits={len(hits)}")
        ranked = rerank(self.reranker, q, hits, top_n=RERANK_TOP_N)
        floor = self.settings.min_rerank_score
        kept = [h for h in ranked if h.score >= floor]
        trace.append(
            f"rerank top={ranked[0].score:.3f}" if ranked else "rerank top=none"
        )
        trace.append(f"chunks kept={len(kept)} min={floor:g}")
        bag.chunks.extend(kept)
        return len(kept)

    def _local(self, seeds: list[str], hops: int, bag: _Bag, trace: list[str]):
        gc = self._call(
            trace, "local_context", local_context, self.db, seeds, hops=hops
        )
        if gc is not None:
            trace.append(
                f"local_context seeds={len(seeds)} hops={hops} facts={len(gc.facts)}"
            )
            bag.local.extend(gc.facts)
        return gc

    def _seeds(
        self, q: str, a: QueryAnalysis, trace: list[str]
    ) -> tuple[list[tuple[str, str]], bool]:
        """``(uid, label)`` of the linked entities, else of the top-3 hybrid entities;
        plus whether they came from the hybrid fallback (no linked entity, no ID)."""
        if a.entities or a.ids:
            return [(e.uid, e.label) for e in a.entities], False
        hits = self._call(
            trace, "hybrid_entities", hybrid_entities, self.db, self.embedder, q
        )
        if hits is None:  # failure already traced
            return [], True
        seeds = [(h.uid, h.label) for h in hits[:SEED_K]]
        trace.append(f"hybrid_entities seeds={len(seeds)}")
        return seeds, True

    @staticmethod
    def _seed_facts_pass(
        hybrid: bool, seeds: list, kept: int, trace: list[str]
    ) -> bool:
        """The hybrid-seed gate: False when hybrid seeds have no supporting chunk."""
        if hybrid and seeds and kept == 0:
            trace.append("hybrid seeds dropped: no chunk >= min_rerank_score")
            return False
        return True

    # -- routes ----------------------------------------------------------------------------

    def _id_lookup(self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]) -> None:
        seeds = [e.uid for e in a.entities if e.method == "id"]
        if seeds:
            self._local(seeds, 1, bag, trace)
        else:
            trace.append("local_context skipped: no known ids")
        self._chunks(q, bag, trace)

    def _profile(self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]) -> None:
        seeds, hybrid = self._seeds(q, a, trace)
        uids = [u for u, _ in seeds]
        own = _Bag()  # seed-derived facts, subject to the hybrid-seed gate
        gc = self._local(uids, 2, own, trace) if uids else None
        n = 0
        for uid, label in seeds:
            if label != "ThreatActor":
                continue
            row = self._call(trace, "actor_profile", actor_profile, self.db, uid)
            if row:
                own.primary.extend(rows_to_facts("actor_profile", [row]))
                n += 1
        trace.append(f"actor_profile rows={n}")
        kept = self._chunks(q, bag, trace)
        if not self._seed_facts_pass(hybrid, seeds, kept, trace):
            return
        bag.primary.extend(own.primary)
        bag.local.extend(own.local)
        if gc is not None and gc.community_uids:
            reps = self._call(
                trace,
                "community_reports",
                self.db.run_read,
                _REPORTS_Q,
                uids=gc.community_uids,
            )
            if reps is not None:
                bag.reports.extend(reps)
                trace.append(f"community_reports n={len(reps)}")

    def _exposure(self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]) -> None:
        actors = [e.uid for e in a.entities if e.label == "ThreatActor"]
        rows = self._call(
            trace,
            "exposure",
            exposure,
            self.db,
            actor_uids=actors or None,
            sector=a.sector,
        )
        if rows is None:
            return
        trace.append(
            f"exposure actors={len(actors)} sector={a.sector} rows={len(rows)}"
        )
        bag.primary.extend(rows_to_facts("exposure", rows))
        techniques = list(dict.fromkeys(t for r in rows for t in r["techniques"]))
        if not techniques:
            return
        cover = self._call(
            trace, "mitigation_coverage", mitigation_coverage, self.db, techniques
        )
        if cover is not None:
            trace.append(
                f"mitigation_coverage techniques={len(techniques)} rows={len(cover)}"
            )
            bag.primary.extend(rows_to_facts("mitigation_coverage", cover))

    def _connection(
        self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]
    ) -> None:
        paths = None
        if len(a.entities) >= 2:
            src, dst = a.entities[0].uid, a.entities[1].uid
            paths = self._call(
                trace, "connection_paths", connection_paths, self.db, src, dst
            )
            if paths is not None:
                n = sum(len(p) for p in paths)
                trace.append(f"connection_paths paths={len(paths)} facts={n}")
        else:
            trace.append(f"connection_paths skipped: entities={len(a.entities)}")
        if paths:
            bag.primary.extend(f for p in paths for f in p)
            return
        trace.append("fallback=PROFILE")
        self._profile(q, a, bag, trace)

    def _prioritize(
        self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]
    ) -> None:
        seeds, hybrid = self._seeds(q, a, trace)
        uids = [u for u, _ in seeds]
        own = _Bag()  # seed-derived facts, subject to the hybrid-seed gate
        if uids:
            self._ppr(uids, own, trace)
            self._local(uids, 2, own, trace)
        kept = self._chunks(q, bag, trace)
        if self._seed_facts_pass(hybrid, seeds, kept, trace):
            bag.primary.extend(own.primary)
            bag.local.extend(own.local)

    def _ppr(self, seeds: list[str], bag: _Bag, trace: list[str]) -> None:
        ranked = self._call(
            trace,
            "ppr",
            personalized_pagerank,
            self.db,
            seeds,
            target_labels=list(PPR_TARGETS),
            k=PPR_K,
        )
        if ranked is None:
            return
        trace.append(f"ppr seeds={len(seeds)} results={len(ranked)}")
        if not ranked:
            return
        rows = self._call(
            trace,
            "ppr_names",
            self.db.run_read,
            _NAMES_Q,
            uids=[u for u, _ in ranked],
            targets=list(PPR_TARGETS),
        )
        meta = {r["uid"]: r for r in rows or []}
        for i, (uid, score) in enumerate(ranked, start=1):
            m = meta.get(uid, {})
            label = f" ({m['label']})" if m.get("label") else ""
            text = (
                f"priority {i}: {node_text(uid, m.get('name'))}{label}, ppr={score:.4f}"
            )
            bag.primary.append(Fact(text, (uid,), "ppr", False, score))

    def _coverage_gap(
        self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]
    ) -> None:
        actors = [e.uid for e in a.entities if e.label == "ThreatActor"]
        if not actors:
            trace.append("coverage_gaps skipped: no ThreatActor entities")
            return
        rows = self._call(
            trace, "coverage_gaps", coverage_gaps, self.db, actors, a.platform
        )
        if rows is not None:
            trace.append(f"coverage_gaps rows={len(rows)}")
            bag.primary.extend(rows_to_facts("coverage_gaps", rows))

    def _aggregate(self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]) -> None:
        # GraphDB.run / run_read open a fresh session per call, so the two branches never
        # share a (non-thread-safe) session. Isolated failures are captured in the worker
        # and traced here, so the trace order does not depend on thread timing.
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cypher = pool.submit(_guard, self.text2cypher.run, q)
            f_chunks = pool.submit(_guard, hybrid_chunks, self.db, self.embedder, q)
            res, cypher_err = f_cypher.result()
            hits, chunks_err = f_chunks.result()
        if cypher_err is not None:
            log.warning("retriever text2cypher failed: %s", cypher_err)
            trace.append(_err("text2cypher", cypher_err))
        else:
            trace.append(f"text2cypher status={res.status} rows={len(res.rows)}")
            if res.status == "ok":
                bag.rows.extend(row_item(i, r) for i, r in enumerate(res.rows, start=1))
        if chunks_err is not None:
            log.warning("retriever hybrid_chunks failed: %s", chunks_err)
            trace.append(_err("hybrid_chunks", chunks_err))
        else:
            self._chunks(q, bag, trace, hits=hits)

    def _global(self, q: str, a: QueryAnalysis, bag: _Bag, trace: list[str]) -> None:
        res = self._call(
            trace,
            "global_search",
            global_search,
            self.db,
            self.llm,
            self.settings,
            q,
            years=a.years or None,
        )
        if res is not None:
            trace.append(
                f"global_search points={len(res.points)} communities={res.communities_used}"
            )
            if res.points:
                bag.points.extend(res.points)
                return
        trace.append("fallback=PROFILE")
        self._profile(q, a, bag, trace)
