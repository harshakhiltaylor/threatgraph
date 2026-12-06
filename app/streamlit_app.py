"""ThreatGraph Streamlit UI. Logic lives in ``app.components``; this file only lays out tabs."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import streamlit.components.v1 as stc

from app import components
from app.components import md_escape
from src.graph.features import similar_actors
from src.retrieve import templates

log = logging.getLogger("threatgraph.ui")
TTL = 300

st.set_page_config(page_title="ThreatGraph", layout="wide")


@st.cache_resource
def get_service():
    return components.build_service()


# st.tabs runs every tab body on each rerun, so DB reads are cached. The service is passed
# as ``_svc``: the leading underscore keeps it out of the cache key.
@st.cache_data(ttl=TTL, show_spinner=False)
def cached_actors(_svc) -> dict[str, str]:
    return components.actor_options(_svc.db)


@st.cache_data(ttl=TTL, show_spinner=False)
def cached_sectors(_svc) -> dict[str, str]:
    return components.sector_options(_svc.db)


@st.cache_data(ttl=TTL, show_spinner=False)
def cached_exposure(_svc, actor_uids, sector, min_epss):
    return templates.exposure(
        _svc.db,
        actor_uids=list(actor_uids) or None,
        sector=sector,
        min_epss=min_epss,
        limit=100,
    )


@st.cache_data(ttl=TTL, show_spinner=False)
def cached_coverage(_svc, techniques):
    return templates.mitigation_coverage(_svc.db, list(techniques), top_n=10)


@st.cache_data(ttl=TTL, show_spinner=False)
def cached_dossier(_svc, uid):
    return templates.actor_profile(_svc.db, uid), similar_actors(_svc.db, uid, 5)


def _fail(what: str, exc: Exception) -> None:
    log.exception("%s failed", what, exc_info=exc)
    st.error(f"{what} failed ({type(exc).__name__}). See the server log for details.")


def tab_ask(svc) -> None:
    q = st.text_input(
        "Question",
        key="ask_q",
        placeholder="Are we exposed to actors targeting finance?",
    )
    if st.button("Ask") and q.strip():
        try:
            with st.spinner("Thinking..."):
                res = svc.ask(q.strip())
            try:
                graph = components.subgraph_html(svc.db, res.retrieval.subgraph_uids)
            except Exception as e:  # noqa: BLE001
                _fail("Subgraph render", e)
                graph = ""
            st.session_state["ask_result"] = res
            st.session_state["ask_html"] = graph
        except Exception as e:  # noqa: BLE001  LLM or DB failure: message, not traceback
            st.session_state.pop("ask_result", None)
            _fail("Ask", e)
    res = st.session_state.get("ask_result")
    if res is None:
        return
    st.markdown(components.safe_answer_markdown(res.answer.text))
    if res.answer.citations:
        st.caption("Citations: " + ", ".join(f"`{c}`" for c in res.answer.citations))
    if res.answer.invalid_citations:
        st.warning(
            "Invalid citations: " + md_escape(", ".join(res.answer.invalid_citations))
        )
    with st.expander("Context used"):
        for it in res.retrieval.context.items:
            st.markdown(f"**[{md_escape(it.key)}]**")
            st.text(it.text)
        st.write(f"Route: `{res.retrieval.route}`")
        st.write("Trace:")
        st.code("\n".join(res.retrieval.trace) or "(empty)")
        st.write(f"Timing: total {res.elapsed_ms} ms, LLM {res.llm_seconds:.1f} s")
        if st.session_state.get("ask_html"):
            stc.html(st.session_state["ask_html"], height=500, scrolling=True)
    if res.navigator is not None:
        st.download_button(
            "Download ATT&CK Navigator layer",
            data=json.dumps(res.navigator, indent=2),
            file_name="navigator_layer.json",
            mime="application/json",
        )


def _names(items: list[dict]) -> str:
    return ", ".join(md_escape(x.get("name") or x["uid"]) for x in items)


def tab_dossier(svc, actors: dict[str, str]) -> None:
    if not actors:
        st.info("No ThreatActors in the graph yet.")
        return
    name = st.selectbox("Threat actor", list(actors))
    uid = actors[name]
    try:
        prof, sims = cached_dossier(svc, uid)
    except Exception as e:  # noqa: BLE001
        _fail("Dossier", e)
        return
    if not prof:
        st.info("No profile found.")
        return
    st.subheader(md_escape(name))
    if prof.get("aliases"):
        st.write("Aliases: " + ", ".join(md_escape(a) for a in prof["aliases"]))
    for key, title in (
        ("sectors", "Targeted sectors"),
        ("countries", "Countries"),
        ("software", "Software"),
        ("cves", "Exploited CVEs"),
        ("campaigns", "Campaigns"),
    ):
        if prof.get(key):
            st.write(f"**{title}:** " + _names(prof[key]))
    st.markdown("**Similar actors**")
    by_uid = {v: k for k, v in actors.items()}
    if sims:
        st.table(
            [
                {"actor": by_uid.get(u, u), "uid": u, "jaccard": round(s, 3)}
                for u, s in sims
            ]
        )
    else:
        st.write("None.")
    st.markdown("**TTPs**")
    ttps = ", ".join(
        md_escape(f"{t['uid']} {t.get('name') or ''}".strip())
        for t in prof.get("techniques", [])
    )
    st.write(ttps or "None.")
    st.markdown("**Documents**")
    for d in prof.get("documents", []):
        st.write(f"- {md_escape(d.get('name') or d['uid'])} (`{d['uid']}`)")
    if not prof.get("documents"):
        st.write("None.")


def tab_exposure(svc, actors: dict[str, str]) -> None:
    try:
        sectors = cached_sectors(svc)
    except Exception as e:  # noqa: BLE001
        _fail("Loading filters", e)
        return
    c1, c2, c3 = st.columns(3)
    sector = c1.selectbox("Sector", ["(any)", *sectors])
    picked = c2.multiselect("Actors", list(actors))
    min_epss = c3.slider("Min EPSS", 0.0, 1.0, 0.0, 0.05)
    try:
        rows = cached_exposure(
            svc,
            tuple(actors[a] for a in picked),
            None if sector == "(any)" else sectors[sector],
            min_epss or None,
        )
        techs = tuple(sorted({t for r in rows for t in r.get("techniques", [])}))
        cover = cached_coverage(svc, techs)
    except Exception as e:  # noqa: BLE001
        _fail("Exposure query", e)
        return
    if not rows:
        st.info("No exposed assets match the filters.")
        return
    st.dataframe(components.exposure_df(rows), width="stretch")
    st.markdown("**Top mitigations (greedy coverage)**")
    st.table(
        [
            {
                "mitigation": c["mitigation"],
                "name": c["name"],
                "new techniques": c["marginal_gain"],
            }
            for c in cover
        ]
    )


def tab_eval() -> None:
    runs = components.list_eval_runs(components.EVAL_DIR)
    if not runs:
        st.info("No evaluation runs found under eval/results.")
        return
    run = st.selectbox("Run", runs, format_func=lambda p: p.name)
    try:
        st.markdown((run / "summary.md").read_text(encoding="utf-8"))
    except OSError as e:
        _fail("Reading summary", e)


st.title("ThreatGraph")
try:
    service = get_service()
except Exception as e:  # noqa: BLE001
    _fail("Starting service", e)
    service = None

actor_map: dict[str, str] = {}
if service:
    try:
        actor_map = cached_actors(service)  # once per rerun, shared by two tabs
    except Exception as e:  # noqa: BLE001
        _fail("Loading actors", e)

t_ask, t_dossier, t_exposure, t_eval = st.tabs(
    ["Ask", "Actor dossier", "Exposure report", "Evaluation"]
)
with t_ask:
    if service:
        tab_ask(service)
with t_dossier:
    if service:
        tab_dossier(service, actor_map)
with t_exposure:
    if service:
        tab_exposure(service, actor_map)
with t_eval:
    tab_eval()
