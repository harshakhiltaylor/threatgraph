# ruff: noqa: BLE001
"""ThreatGraph Streamlit UI. Logic lives in ``app.components``; this file only lays out tabs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import streamlit.components.v1 as stc

from app import components
from src.graph.features import similar_actors
from src.retrieve import templates

st.set_page_config(page_title="ThreatGraph", layout="wide")


@st.cache_resource
def get_service():
    return components.build_service()


def _fail(what: str, exc: Exception) -> None:
    st.error(f"{what} failed: {type(exc).__name__}: {exc}")


def tab_ask(svc) -> None:
    q = st.text_input(
        "Question",
        key="ask_q",
        placeholder="Are we exposed to actors targeting finance?",
    )
    if st.button("Ask") and q.strip():
        try:
            with st.spinner("Thinking..."):
                st.session_state["ask_result"] = svc.ask(q.strip())
        except Exception as e:  # LLM or DB failure: message, not traceback
            st.session_state.pop("ask_result", None)
            _fail("Ask", e)
    res = st.session_state.get("ask_result")
    if res is None:
        return
    st.markdown(res.answer.text)
    if res.answer.citations:
        st.caption("Citations: " + ", ".join(f"`{c}`" for c in res.answer.citations))
    if res.answer.invalid_citations:
        st.warning("Invalid citations: " + ", ".join(res.answer.invalid_citations))
    with st.expander("Context used"):
        for it in res.retrieval.context.items:
            st.markdown(f"**[{it.key}]**")
            st.text(it.text)
        st.write(f"Route: `{res.retrieval.route}`")
        st.write("Trace:")
        st.code("\n".join(res.retrieval.trace) or "(empty)")
        st.write(f"Timing: total {res.elapsed_ms} ms, LLM {res.llm_seconds:.1f} s")
        try:
            stc.html(
                components.subgraph_html(svc.db, res.retrieval.subgraph_uids),
                height=500,
                scrolling=True,
            )
        except Exception as e:
            _fail("Subgraph render", e)
    if res.navigator is not None:
        st.download_button(
            "Download ATT&CK Navigator layer",
            data=json.dumps(res.navigator, indent=2),
            file_name="navigator_layer.json",
            mime="application/json",
        )


def tab_dossier(svc) -> None:
    try:
        actors = components.actor_options(svc.db)
    except Exception as e:
        _fail("Loading actors", e)
        return
    if not actors:
        st.info("No ThreatActors in the graph yet.")
        return
    name = st.selectbox("Threat actor", list(actors))
    uid = actors[name]
    try:
        prof = templates.actor_profile(svc.db, uid)
        sims = similar_actors(svc.db, uid, 5)
    except Exception as e:
        _fail("Dossier", e)
        return
    if not prof:
        st.info("No profile found.")
        return
    st.subheader(name)
    if prof.get("aliases"):
        st.write("Aliases: " + ", ".join(prof["aliases"]))
    for key, title in (
        ("sectors", "Targeted sectors"),
        ("countries", "Countries"),
        ("software", "Software"),
        ("cves", "Exploited CVEs"),
        ("campaigns", "Campaigns"),
    ):
        if prof.get(key):
            st.write(
                f"**{title}:** "
                + ", ".join(f"{x.get('name') or x['uid']}" for x in prof[key])
            )
    st.markdown("**Similar actors**")
    names = {v: k for k, v in actors.items()}
    if sims:
        st.table(
            [
                {"actor": names.get(u, u), "uid": u, "jaccard": round(s, 3)}
                for u, s in sims
            ]
        )
    else:
        st.write("None.")
    st.markdown("**TTPs**")
    st.write(
        ", ".join(
            f"{t['uid']} {t.get('name') or ''}".strip()
            for t in prof.get("techniques", [])
        )
        or "None."
    )
    st.markdown("**Documents**")
    for d in prof.get("documents", []):
        st.write(f"- {d.get('name') or d['uid']} (`{d['uid']}`)")
    if not prof.get("documents"):
        st.write("None.")


def tab_exposure(svc) -> None:
    try:
        sectors = components.sector_options(svc.db)
        actors = components.actor_options(svc.db)
    except Exception as e:
        _fail("Loading filters", e)
        return
    c1, c2, c3 = st.columns(3)
    sector = c1.selectbox("Sector", ["(any)", *sectors])
    picked = c2.multiselect("Actors", list(actors))
    min_epss = c3.slider("Min EPSS", 0.0, 1.0, 0.0, 0.05)
    try:
        rows = templates.exposure(
            svc.db,
            actor_uids=[actors[a] for a in picked] or None,
            sector=None if sector == "(any)" else sectors[sector],
            min_epss=min_epss or None,
            limit=100,
        )
        techs = sorted({t for r in rows for t in r.get("techniques", [])})
        cover = templates.mitigation_coverage(svc.db, techs, top_n=10)
    except Exception as e:
        _fail("Exposure query", e)
        return
    if not rows:
        st.info("No exposed assets match the filters.")
        return
    st.dataframe(components.exposure_df(rows), use_container_width=True)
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
except Exception as e:
    _fail("Starting service", e)
    service = None

t_ask, t_dossier, t_exposure, t_eval = st.tabs(
    ["Ask", "Actor dossier", "Exposure report", "Evaluation"]
)
with t_ask:
    if service:
        tab_ask(service)
with t_dossier:
    if service:
        tab_dossier(service)
with t_exposure:
    if service:
        tab_exposure(service)
with t_eval:
    tab_eval()
