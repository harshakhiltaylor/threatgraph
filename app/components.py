"""Testable UI logic for the Streamlit app: subgraph rendering, tables, eval-run discovery."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pandas as pd
from pyvis.network import Network

NODE_COLORS: dict[str, str] = {
    "ThreatActor": "#d62728",
    "Technique": "#1f77b4",
    "Software": "#9467bd",
    "Vulnerability": "#ff7f0e",
    "Mitigation": "#2ca02c",
    "Campaign": "#8c564b",
    "Document": "#7f7f7f",
    "Chunk": "#bcbd22",
    "Asset": "#17becf",
    "Product": "#e377c2",
    "Sector": "#aec7e8",
    "Country": "#98df8a",
}
DEFAULT_COLOR = "#999999"

EXPOSURE_COLUMNS = [
    "asset", "cve", "product", "criticality", "epss", "ransomware",
    "actors", "techniques", "mitigations",
]  # fmt: skip

# One row per edge among the (capped) node set; a node with no edge yields one row with
# a null ``dst``. Node names come from documents: untrusted.
_SUBGRAPH_Q = """
MATCH (n) WHERE n.uid IN $uids
WITH n ORDER BY n.uid LIMIT $max_nodes
WITH collect(n) AS ns
UNWIND ns AS a
OPTIONAL MATCH (a)-[r]->(b) WHERE b IN ns
RETURN a.uid AS src, labels(a) AS src_labels, coalesce(a.name, a.title, a.uid) AS src_name,
       type(r) AS rel, coalesce(r.authoritative, false) AS authoritative,
       b.uid AS dst, labels(b) AS dst_labels, coalesce(b.name, b.title, b.uid) AS dst_name
"""


def _color(labels: list[str] | None) -> str:
    for lab in labels or []:
        if lab in NODE_COLORS:
            return NODE_COLORS[lab]
    return DEFAULT_COLOR


def read(db: Any, query: str, **params: Any) -> list[dict]:
    """Run a read query: ``run_read`` when the db has it, else ``run``."""
    fn = getattr(db, "run_read", None) or db.run
    return fn(query, **params)


_ANGLES = str.maketrans({"<": "\uff1c", ">": "\uff1e"})
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~$&])")


def _plain_label(text: Any) -> str:
    """vis.js renders ``label`` as plain text, so no HTML escaping (``AT&T`` stays). pyvis
    embeds labels in a ``<script>`` JSON blob, so ``<`` and ``>`` become fullwidth lookalikes."""
    return str(text).translate(_ANGLES)


def md_escape(text: Any) -> str:
    """Backslash-escape markdown specials in untrusted text interpolated into st.markdown."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def citations_caption(citations: list[str]) -> str:
    """Caption listing citation keys. Keys come from model output, so every markdown special
    (backticks included) is escaped rather than wrapping them in code spans."""
    return "Citations: " + ", ".join(md_escape(c) for c in citations)


_CDN_LINK = re.compile(
    r"<link\b[^>]*\bhref=[\"']https?://[^>]*>", re.IGNORECASE | re.DOTALL
)
_CDN_SCRIPT = re.compile(
    r"<script\b[^>]*\bsrc=[\"']https?://[^>]*>\s*</script>", re.IGNORECASE | re.DOTALL
)
_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_AUTOLINK = re.compile(r"<https?://[^>\s]*>", re.IGNORECASE)
_MD_REF_IMAGE = re.compile(r"!\[([^\]]*)\]\[[^\]]*\]")
_RAW_URL = re.compile(r"(?<![(\[])https?://[^\s)\]>]+", re.IGNORECASE)


def safe_answer_markdown(text: str) -> str:
    """LLM answer text made safe for st.markdown: Markdown images (which the browser would
    fetch at render time) are replaced by their alt text, and raw or auto-linked http(s) URLs
    are removed. ``[text](url)`` links stay (they are only fetched on click)."""
    text = _MD_IMAGE.sub(r"\1", text)
    text = _MD_REF_IMAGE.sub(r"\1", text)
    text = _MD_AUTOLINK.sub("", text)
    return _RAW_URL.sub("", text)


def subgraph_html(db: Any, uids: set[str], max_nodes: int = 60) -> str:
    """pyvis HTML of the nodes in ``uids`` and the edges among them (at most
    ``max_nodes`` nodes). Nodes are coloured by label; edges not authoritative
    (LLM-reported) are dashed. All text is HTML-escaped."""
    rows = (
        read(db, _SUBGRAPH_Q, uids=sorted(uids), max_nodes=int(max_nodes))
        if uids
        else []
    )
    net = Network(height="480px", width="100%", directed=True, cdn_resources="in_line")
    seen: set[str] = set()

    def add(uid: str, labels: list[str] | None, name: str | None) -> bool:
        if uid in seen:
            return True
        if len(seen) >= max_nodes:
            return False
        label = _plain_label(name or uid)
        title = html.escape(f"{name or uid} - {uid} ({', '.join(labels or [])})")
        net.add_node(html.escape(uid), label=label, title=title, color=_color(labels))
        seen.add(uid)
        return True

    for r in rows:
        if not add(r["src"], r.get("src_labels"), r.get("src_name")):
            continue
        dst = r.get("dst")
        if dst is None or not add(dst, r.get("dst_labels"), r.get("dst_name")):
            continue
        net.add_edge(
            html.escape(r["src"]),
            html.escape(dst),
            title=html.escape(str(r.get("rel") or "")),
            dashes=not r.get("authoritative", False),
        )
    # pyvis 0.3.2 emits Bootstrap <link>/<script> from a CDN even with in_line resources
    page = net.generate_html(notebook=False)
    page = _CDN_LINK.sub("", page)
    return _CDN_SCRIPT.sub("", page)


def exposure_df(rows: list[dict]) -> pd.DataFrame:
    """Exposure rows as a table in fixed column order; list cells joined with ', '."""
    out = []
    for r in rows:
        rec = {c: r.get(c) for c in EXPOSURE_COLUMNS}
        for c in ("actors", "techniques", "mitigations"):
            rec[c] = ", ".join(str(x) for x in (r.get(c) or []))
        out.append(rec)
    return pd.DataFrame(out, columns=EXPOSURE_COLUMNS)


def list_eval_runs(results_dir: Path) -> list[Path]:
    """Run dirs under ``results_dir`` holding a ``summary.md``, newest first."""
    if not results_dir.is_dir():
        return []
    runs = [
        p for p in results_dir.iterdir() if p.is_dir() and (p / "summary.md").is_file()
    ]
    return sorted(runs, key=lambda p: p.name, reverse=True)


def actor_options(db: Any) -> dict[str, str]:
    """ThreatActor ``name -> uid`` for the dossier select box."""
    rows = read(
        db, "MATCH (a:ThreatActor) RETURN a.uid AS uid, a.name AS name ORDER BY name"
    )
    return {f"{r['name']}": r["uid"] for r in rows if r.get("name")}


def sector_options(db: Any) -> dict[str, str]:
    rows = read(
        db, "MATCH (s:Sector) RETURN s.uid AS uid, s.name AS name ORDER BY name"
    )
    return {str(r["name"] or r["uid"]): r["uid"] for r in rows}


EVAL_DIR = Path(__file__).resolve().parent.parent / "eval" / "results"


def build_service() -> Any:
    """The real ThreatGraphService; ``TG_UI_FAKE=1`` makes it offline (no Ollama).
    Module-level so tests can monkeypatch it."""
    import os

    from src.config import get_settings
    from src.service import ThreatGraphService

    return ThreatGraphService(get_settings(), fake=os.environ.get("TG_UI_FAKE") == "1")
