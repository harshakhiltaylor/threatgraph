"""ThreatGraph CLI (``tg``)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from src.config import get_settings
from src.corpus.chunk import run_corpus
from src.db import GraphDB
from src.embed import HashEmbedder, get_embedder
from src.graph.reports import fake_enrich_llm, run_enrich
from src.ingest.download import SOURCES, download_source
from src.ingest.pipeline import (
    OFFLINE_FILES,
    offline_paths_from_dir,
    run_ingest,
    seed_reference_nodes,
)
from src.llm import OllamaLLM, ensure_model
from src.schema import LABELS, REL_TYPES, apply_schema

app = typer.Typer(no_args_is_help=True, help="ThreatGraph: GraphRAG over cyber threat intelligence.")
console = Console()


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
        force=True,
    )
    for noisy in ("neo4j", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # "label/type does not exist" notifications on an empty or partial graph
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)


@app.command("init-db")
def init_db() -> None:
    """Create constraints and indexes, and seed Sector and Country nodes."""
    s = get_settings()
    db = GraphDB.from_settings(s)
    try:
        apply_schema(db, s.embed_dim)
        counts = seed_reference_nodes(db)
    finally:
        db.close()
    console.print(f"schema applied; seeded {counts}")


@app.command()
def download(
    force: Annotated[bool, typer.Option("--force", help="Re-download today's snapshot.")] = False,
) -> None:
    """Download every bulk source into data/raw/<source>/<date>/."""
    s = get_settings()
    for name in SOURCES:
        path = download_source(name, s, force=force)
        console.print(f"{name}: {path}")


_OFFLINE_HELP = (
    "Load local files instead of downloading, with no network calls: "
    + ", ".join(OFFLINE_FILES.values())
    + ", plus CVE records named cve_<CVE-ID>.json or <CVE-ID>.json. Missing files skip their stage."
)


@app.command()
def ingest(
    offline_dir: Annotated[
        Path | None, typer.Option("--offline-dir", exists=True, file_okay=False, help=_OFFLINE_HELP)
    ] = None,
) -> None:
    """Build the backbone graph (ATT&CK, MISP, KEV, CVE, CWE, CAPEC, CTID, EPSS, inventory)."""
    s = get_settings()
    db = GraphDB.from_settings(s)
    t0 = time.perf_counter()
    try:
        offline = offline_paths_from_dir(offline_dir) if offline_dir else None
        counts = run_ingest(s, db, offline_paths=offline)
    finally:
        db.close()
    console.print(_table("Ingested", counts))
    console.print(f"ingest finished in {time.perf_counter() - t0:.1f}s")


@app.command()
def corpus(
    max_n: Annotated[
        int | None, typer.Option("--max", help="Max advisories (default: settings.max_advisories).")
    ] = None,
    fake_embed: Annotated[
        bool,
        typer.Option(
            "--fake-embed",
            help="Use the 32-dim hash embedder; only valid on a DB whose vector indexes are dim 32.",
        ),
    ] = False,
) -> None:
    """Fetch CISA advisories, build the lexical graph, save gold, embed nodes."""
    s = get_settings()
    db = GraphDB.from_settings(s)
    t0 = time.perf_counter()
    try:
        res = run_corpus(s, db, get_embedder(s, fake=fake_embed), max_n=max_n)
    finally:
        db.close()
    t = Table(title="Corpus")
    t.add_column("metric")
    t.add_column("count", justify="right")
    for k in ("documents", "chunks", "mentions", "skipped"):
        t.add_row(k, f"{res[k]:,}")
    for label, n in res["embedded"].items():
        t.add_row(f"embedded {label}", f"{n:,}")
    console.print(t)
    console.print(f"corpus finished in {time.perf_counter() - t0:.1f}s")


def _vector_dim(db: GraphDB, index: str) -> int | None:
    rows = db.run("SHOW INDEXES YIELD name, options WHERE name = $n RETURN options", n=index)
    if not rows:
        return None
    return int(rows[0]["options"]["indexConfig"]["vector.dimensions"])


@app.command()
def enrich(
    fake: Annotated[
        bool,
        typer.Option(
            "--fake",
            help=(
                "Smoke test only: FakeLLM placeholder reports and the 32-dim hash embedder. "
                "Only for a test DB whose vector indexes are dim 32; refused on any other DB. "
                "Never use on the live graph."
            ),
        ),
    ] = False,
) -> None:
    """Degree, Leiden communities, community reports, reported summaries, embeddings."""
    s = get_settings()
    db = GraphDB.from_settings(s)
    t0 = time.perf_counter()
    llm = None
    try:
        if fake:
            embedder = HashEmbedder()
            dim = _vector_dim(db, "community_emb")
            if dim is not None and dim != embedder.dim:
                console.print(
                    f"[red]--fake needs a dim-{embedder.dim} test DB; community_emb is dim {dim}. "
                    "Refusing to write fake reports.[/red]"
                )
                raise typer.Exit(1)
            llm = fake_enrich_llm()
        else:
            ensure_model(s)
            llm = OllamaLLM(s, s.data_dir / "cache" / "llm.sqlite")
            embedder = get_embedder(s)
        res = run_enrich(s, db, llm, embedder)
    finally:
        if llm is not None and hasattr(llm, "close"):
            llm.close()
        db.close()
    t = Table(title="Enrich")
    t.add_column("metric")
    t.add_column("count", justify="right")
    for k, v in res.items():
        t.add_row(k, f"{v:,}")
    console.print(t)
    console.print(f"enrich finished in {time.perf_counter() - t0:.1f}s")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="Question to ask the knowledge graph.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the full result as JSON.")] = False,
    show_context: Annotated[
        bool, typer.Option("--show-context", help="Print the rendered retrieval context.")
    ] = False,
    fake: Annotated[
        bool, typer.Option("--fake", help="Offline smoke test: FakeLLM, hash embedder, overlap reranker.")
    ] = False,
) -> None:
    """Answer a question with citations from the graph."""
    import json as _json

    from src.retrieve.context import render
    from src.service import ThreatGraphService, write_navigator

    s = get_settings()
    with ThreatGraphService(s, fake=fake) as svc:
        res = svc.ask(question)
    a, r = res.answer, res.retrieval
    nav_path = write_navigator(res.navigator, s, fake=fake) if res.navigator else None
    if as_json:
        out = {
            "question": res.question,
            "text": a.text,
            "citations": a.citations,
            "abstained": a.abstained,
            "invalid_citations": a.invalid_citations,
            "model": a.model,
            "route": r.route,
            "trace": r.trace,
            "subgraph_uids": sorted(r.subgraph_uids),
            "technique_uids": sorted(r.technique_uids),
            "navigator": res.navigator,
            "navigator_path": str(nav_path) if nav_path else None,
            **({"context": render(r.context)} if show_context else {}),
            "llm_seconds": round(res.llm_seconds, 3),
            "retrieval_ms": r.elapsed_ms,
            "elapsed_ms": res.elapsed_ms,
        }
        typer.echo(_json.dumps(out, indent=2))
        return
    if show_context:
        console.print(render(r.context), markup=False)
        console.print()
    console.print(a.text, markup=False)
    console.print(f"citations: {', '.join(a.citations) or '-'}", markup=False)
    if a.invalid_citations:
        console.print(f"removed invalid citations: {', '.join(a.invalid_citations)}", markup=False)
    console.print(f"route: {r.route}  model: {a.model}", markup=False)
    for line in r.trace:
        console.print(f"  trace: {line}", markup=False)
    console.print(
        f"retrieval {r.elapsed_ms} ms, llm {res.llm_seconds:.1f}s, total {res.elapsed_ms} ms",
        markup=False,
    )
    if nav_path:
        console.print(f"navigator layer: {nav_path}", markup=False)


@app.command()
def stats() -> None:
    """Node counts per label and relationship counts per type in the live graph."""
    s = get_settings()
    db = GraphDB.from_settings(s)
    try:
        counts: dict[str, int] = {}
        for label in sorted(LABELS):  # whitelisted identifiers only
            counts[label] = db.run(f"MATCH (n:`{label}`) RETURN count(n) AS c")[0]["c"]
        for typ in sorted(REL_TYPES):
            counts[typ] = db.run(f"MATCH ()-[r:`{typ}`]->() RETURN count(r) AS c")[0]["c"]
    finally:
        db.close()
    console.print(_table("Graph", counts))


def _table(title: str, counts: dict[str, int]) -> Table:
    t = Table(title=title)
    t.add_column("kind")
    t.add_column("name")
    t.add_column("count", justify="right")
    nodes = sorted((k, v) for k, v in counts.items() if k in LABELS and v)
    rels = sorted((k, v) for k, v in counts.items() if k in REL_TYPES and v)
    for kind, rows in (("node", nodes), ("rel", rels)):
        for k, v in rows:
            t.add_row(kind, k, f"{v:,}")
    t.add_section()
    t.add_row("node", "total", f"{sum(v for _, v in nodes):,}")
    t.add_row("rel", "total", f"{sum(v for _, v in rels):,}")
    return t


if __name__ == "__main__":
    app()
