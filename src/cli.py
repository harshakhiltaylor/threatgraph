"""ThreatGraph CLI (``tg``)."""

from __future__ import annotations

import json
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
from src.embed import get_embedder
from src.extract.models import ChunkExtraction
from src.extract.pipeline import EVAL_FILE, VARIANTS, ExtractionAborted, run_extraction
from src.extract.technique_linker import LinkDecision
from src.ingest.download import SOURCES, download_source
from src.ingest.pipeline import (
    OFFLINE_FILES,
    offline_paths_from_dir,
    run_ingest,
    seed_reference_nodes,
)
from src.llm import FakeLLM, OllamaLLM, ensure_model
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


@app.command()
def extract(
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="Max documents (documents with gold first, newest first)."),
    ] = None,
    fake: Annotated[
        bool,
        typer.Option(
            "--fake",
            help=(
                "Smoke test only: a FakeLLM that extracts nothing plus the 32-dim hash embedder. "
                "Refused unless the DB's vector indexes are dim 32; never stamps extracted_at."
            ),
        ),
    ] = False,
    redo: Annotated[
        bool, typer.Option("--redo", help="Re-extract documents that already have extracted_at.")
    ] = False,
) -> None:
    """LLM extraction over the corpus (resumable), then write extraction_eval.json."""
    if fake and redo:
        console.print("[red]--fake cannot be combined with --redo[/red] (it would replace real data)")
        raise typer.Exit(1)
    s = get_settings()
    if fake:
        empty = ChunkExtraction(entities=[], relations=[], behaviors=[])
        llm = FakeLLM({"ChunkExtraction": empty, "LinkDecision": LinkDecision()})
    else:
        ensure_model(s)
        llm = OllamaLLM(s, s.data_dir / "cache" / "llm.sqlite")
    embedder = get_embedder(s, fake=fake)
    db = GraphDB.from_settings(s)
    try:
        st = run_extraction(s, db, llm, embedder, limit=limit, redo=redo, mark_done=not fake)
    except (ExtractionAborted, ValueError) as exc:
        console.print(f"[red]extraction aborted:[/red] {exc}")
        raise typer.Exit(1) from exc
    finally:
        db.close()
        if isinstance(llm, OllamaLLM):
            llm.close()

    t = Table(title="Extraction")
    t.add_column("metric")
    t.add_column("value", justify="right")
    for k, v in st.as_dict().items():
        t.add_row(k, f"{v:.1f}" if isinstance(v, float) else str(v))
    tr = llm.tracker
    t.add_row("llm calls / cache hits", f"{tr.calls} / {tr.cache_hits}")
    if st.chunks_total:
        t.add_row("s/chunk (extract)", f"{st.extract_seconds / st.chunks_total:.1f}")
    if st.link_calls:
        t.add_row("s/link batch", f"{st.link_seconds / st.link_calls:.1f}")
    console.print(t)

    ev = json.loads((s.data_dir / "processed" / EVAL_FILE).read_text(encoding="utf-8"))
    e = Table(title=f"Technique eval ({ev['docs_evaluated']} docs with gold)")
    for col in ("variant", "micro P", "micro R", "micro F1", "macro F1", "recall non-literal"):
        e.add_column(col, justify="right")

    def f(x: float | None) -> str:
        return "-" if x is None else f"{x:.3f}"

    if ev["micro"] is None:
        console.print("no extracted document with gold techniques to evaluate")
        console.print(f"extraction finished in {st.seconds:.1f}s")
        return
    for v in VARIANTS:
        mi, ma = ev["micro"][v], ev["macro"][v]
        e.add_row(
            v, f(mi["precision"]), f(mi["recall"]), f(mi["f1"]), f(ma["f1"]),
            f(mi["recall_nonliteral"]),
        )
    console.print(e)
    console.print(f"graph: {ev['graph']}")
    console.print(f"extraction finished in {st.seconds:.1f}s")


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
