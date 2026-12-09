"""``run_eval``: extraction, entity-resolution, QA and global-pairwise suites.

Output: ``<out_dir>/<UTC timestamp>/results.jsonl`` (one row per suite/system/item) and
``summary.md`` (one table per suite).
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config import Settings
from src.db import GraphDB
from src.eval.baselines import (
    ClosedBook,
    FullSystem,
    GraphOnlyT2C,
    SystemOutput,
    VectorRAG,
)
from src.eval.gold import QAItem, alias_holdout, load_handwritten
from src.eval.judge import CRITERIA, judge_answer, pairwise_detailed
from src.eval.metrics import (
    abstention_correct,
    answer_ids,
    is_unanswerable,
    mrr,
    recall_at_k,
    set_prf,
)
from src.eval.qa_gen import generate_template_questions
from src.extract.pipeline import EVAL_FILE
from src.extract.resolver import AliasIndex, EntityResolver

log = logging.getLogger(__name__)

ALL_SYSTEMS = ("closed_book", "vector_rag", "t2c_only", "full")
ALL_SUITES = ("extraction", "er", "qa", "global")
KS = (5, 10)
_ER_TYPE = "ThreatActor"


def parse_names(raw: str, allowed: tuple[str, ...], kind: str) -> list[str]:
    """Comma-separated ``raw`` -> names, order kept, duplicates dropped. Unknown or empty
    lists raise ``ValueError`` naming the offenders."""
    names = [n.strip() for n in raw.split(",") if n.strip()]
    return check_names(names, allowed, kind)


def check_names(names: list[str], allowed: tuple[str, ...], kind: str) -> list[str]:
    bad = [n for n in names if n not in allowed]
    if bad:
        raise ValueError(
            f"unknown {kind}(s): {', '.join(bad)}; choose from {', '.join(allowed)}"
        )
    if not names:
        raise ValueError(f"no {kind} given; choose from {', '.join(allowed)}")
    return list(dict.fromkeys(names))


def _build_system(name: str, svc) -> Any:
    return {
        "closed_book": lambda: ClosedBook(svc.llm, svc.settings),
        "vector_rag": lambda: VectorRAG(svc.db, svc.embedder, svc.llm, svc.settings),
        "t2c_only": lambda: GraphOnlyT2C(svc.db, svc.llm, svc.settings),
        "full": lambda: FullSystem(svc),
    }[name]()


# ---- suites -----------------------------------------------------------------------


def _suite_extraction(settings: Settings) -> list[dict]:
    path = settings.data_dir / "processed" / EVAL_FILE
    if not path.exists():
        log.warning("extraction eval file missing: %s", path)
        return [{"suite": "extraction", "system": "extractor", "status": "missing"}]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning("extraction eval file unreadable: %s", e)
        return [{"suite": "extraction", "system": "extractor", "status": "missing"}]
    micro = data.get("micro") or {}
    rows = [
        {
            "suite": "extraction",
            "system": "extractor",
            "status": "ok",
            "variant": variant,
            "docs_evaluated": data.get("docs_evaluated"),
            **{k: m.get(k) for k in ("precision", "recall", "f1", "recall_nonliteral")},
        }
        for variant, m in micro.items()
    ]
    return rows or [
        {"suite": "extraction", "system": "extractor", "status": "no_docs",
         "docs_evaluated": data.get("docs_evaluated", 0)}
    ]  # fmt: skip


def _er_resolver(svc, db: GraphDB) -> tuple[list[tuple[str, str]], EntityResolver]:
    """Hold-out pairs and a resolver whose index lacks the held-out aliases. The vector and
    LLM steps are off: node embeddings were built from the full alias lists, so they would
    leak the held-out aliases."""
    holdout = alias_holdout(db)
    index = AliasIndex.from_db(db).without(alias for alias, _ in holdout)
    resolver = EntityResolver(
        db, svc.embedder, svc.llm, svc.settings, index, use_vector=False
    )
    return holdout, resolver


def _suite_er(svc, db: GraphDB) -> list[dict]:
    holdout, resolver = _er_resolver(svc, db)
    rows = []
    for alias, uid in holdout:
        try:
            res = resolver.resolve(alias, _ER_TYPE)
            got, method = (res.uid, res.method) if res else (None, "unresolved")
        except Exception as e:  # noqa: BLE001 - one bad alias must not end the run
            log.warning("resolver failed on %r: %s", alias, e)
            got, method = None, "error"
        rows.append(
            {"suite": "er", "system": "resolver", "item_id": f"alias:{alias}", "alias": alias,
             "gold_uid": uid, "resolved_uid": got, "method": method, "correct": got == uid}
        )  # fmt: skip
    return rows


def _load_items(db: GraphDB, handwritten: Path) -> tuple[list[QAItem], list[QAItem]]:
    """``(qa items, global items)`` each sorted by id. GLOBAL handwritten items are global only."""
    items = generate_template_questions(db) + load_handwritten(handwritten)
    by_id = {i.id: i for i in items}
    ordered = [by_id[k] for k in sorted(by_id)]
    return [i for i in ordered if i.qtype != "GLOBAL"], [
        i for i in ordered if i.qtype == "GLOBAL"
    ]


def stratified_limit(items: list[QAItem], limit: int | None) -> list[QAItem]:
    """First ``limit`` items round-robin over templates (templates sorted by name, items by id
    within a template), returned in id order. Deterministic; no template dominates."""
    if limit is None or limit >= len(items):
        return sorted(items, key=lambda i: i.id)
    groups: dict[str, list[QAItem]] = defaultdict(list)
    for i in sorted(items, key=lambda i: i.id):
        groups[i.template].append(i)
    picked: list[QAItem] = []
    queues = [groups[t] for t in sorted(groups)]
    while len(picked) < limit and any(queues):
        for q in queues:
            if q and len(picked) < limit:
                picked.append(q.pop(0))
    return sorted(picked, key=lambda i: i.id)


def _hostnames(db: GraphDB) -> set[str]:
    return {
        r["h"]
        for r in db.run(
            "MATCH (a:Asset) WHERE a.hostname IS NOT NULL RETURN a.hostname AS h"
        )
    }


def _reference(item: QAItem) -> str | None:
    if item.gold_answers:
        return "Expected: " + ", ".join(sorted(item.gold_answers))
    if is_unanswerable(item):
        return "The knowledge base has no answer; the correct response is to abstain."
    return None


def _qa_row(system, item: QAItem, out: SystemOutput, hosts: set[str], svc) -> dict:
    row: dict[str, Any] = {
        "suite": "qa", "status": "ok", "system": system.name, "item_id": item.id, "question": item.question,
        "qtype": item.qtype, "template": item.template, "org_specific": item.org_specific,
        "post_cutoff": item.post_cutoff, "answer": out.answer, "abstained": out.abstained,
        "retrieved_ids": out.retrieved_ids, "llm_seconds": round(out.llm_seconds, 4),
        "elapsed_ms": out.elapsed_ms,
    }  # fmt: skip
    if item.gold_answers:
        prf = set_prf(answer_ids(out.answer, hosts), item.gold_answers)
        row.update(precision=prf.precision, recall=prf.recall, f1=prf.f1)
    else:
        row.update(precision=None, recall=None, f1=None)
    for k in KS:
        row[f"recall_at_{k}"] = (
            recall_at_k(out.retrieved_ids, item.gold_support, k)
            if item.gold_support
            else None
        )
    row["mrr"] = (
        mrr(out.retrieved_ids, item.gold_support) if item.gold_support else None
    )
    t0 = time.perf_counter()
    js = judge_answer(
        svc.llm,
        svc.settings,
        item.question,
        out.answer,
        out.context_text,
        _reference(item),
    )
    row["judge_seconds"] = round(time.perf_counter() - t0, 4)
    row["judge_failed"] = js.failed
    row.update(
        judge_correctness=js.correctness, judge_faithfulness=js.faithfulness,
        judge_relevance=js.relevance, judge_rationale=js.rationale,
    )  # fmt: skip
    row["unanswerable"] = is_unanswerable(item)
    row["abstention_correct"] = abstention_correct(item, out)
    return row


def _error_row(suite: str, system: str, item: QAItem, e: Exception) -> dict:
    log.warning("%s/%s failed on %s: %s", suite, system, item.id, e)
    return {
        "suite": suite, "system": system, "item_id": item.id, "status": "error",
        "qtype": item.qtype, "template": item.template, "org_specific": item.org_specific,
        "post_cutoff": item.post_cutoff, "error_type": type(e).__name__, "error": str(e)[:200],
    }  # fmt: skip


def _suite_qa(
    items: list[QAItem], systems: list[Any], hosts: set[str], svc
) -> list[dict]:
    rows = []
    for item in items:
        for system in systems:
            try:
                rows.append(
                    _qa_row(system, item, system.run(item.question), hosts, svc)
                )
            except Exception as e:  # noqa: BLE001 - one bad item must not end the run
                rows.append(_error_row("qa", system.name, item, e))
    return rows


def _suite_global(items: list[QAItem], svc) -> list[dict]:
    full, vec = _build_system("full", svc), _build_system("vector_rag", svc)
    name = "full_vs_vector_rag"
    rows = []
    for item in items:
        try:
            a, b = full.run(item.question), vec.run(item.question)
            wins, failures = pairwise_detailed(
                svc.llm, svc.settings, item.question, a.answer, b.answer
            )
        except Exception as e:  # noqa: BLE001 - one bad item must not end the run
            rows.append(_error_row("global", name, item, e))
            continue
        rows.append(
            {"suite": "global", "system": name, "status": "ok", "item_id": item.id,
             "question": item.question, "win_rates": wins, "pairwise_failures": failures,
             "llm_seconds": round(a.llm_seconds + b.llm_seconds, 4),
             "elapsed_ms": a.elapsed_ms + b.elapsed_ms}
        )  # fmt: skip
    return rows


# ---- summary ----------------------------------------------------------------------


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _judged(rows: list[dict], key: str) -> float | None:
    """Mean of a judge score, ignoring 0 (not judged: no reference, or the judge failed)."""
    return _mean([r for r in rows if r[key] > 0], key)


def _f(v: float | None, nd: int = 3) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def _qa_table(rows: list[dict], systems: list[str], group: str | None) -> list[str]:
    """One row per (group, system). Metric means use ``status == "ok"`` rows only; ``errors``
    counts the rest. closed_book has no retrieval or context, so R@k, MRR and judge faith
    show ``-`` for it."""
    head = (
        "| " + ("group | " if group else "")
        + "system | n | errors | P | R | F1 | R@5 | R@10 | MRR | judge corr | judge faith | judge rel"
        " | judge fails | abstain acc (unanswerable) | false abstain (answerable) | llm s | mean ms |"
    )  # fmt: skip
    ncols = head.count("|") - 1
    out = [head, "|" + "---|" * ncols]
    keyed: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        keyed[(str(r[group]) if group else "", r["system"])].append(r)
    for g in sorted({k[0] for k in keyed}):
        for s in systems:
            allr = keyed.get((g, s))
            if not allr:
                continue
            rs = [r for r in allr if r["status"] == "ok"]
            errs = len(allr) - len(rs)
            cb = s == "closed_book"
            un = [r for r in rs if r["unanswerable"]]
            an = [r for r in rs if not r["unanswerable"]]
            cells = [
                s, str(len(rs)), str(errs), _f(_mean(rs, "precision")), _f(_mean(rs, "recall")),
                _f(_mean(rs, "f1")),
                "-" if cb else _f(_mean(rs, "recall_at_5")),
                "-" if cb else _f(_mean(rs, "recall_at_10")),
                "-" if cb else _f(_mean(rs, "mrr")),
                _f(_judged(rs, "judge_correctness"), 2),
                "-" if cb else _f(_judged(rs, "judge_faithfulness"), 2),
                _f(_judged(rs, "judge_relevance"), 2),
                str(sum(r["judge_failed"] for r in rs)),
                _f(sum(r["abstention_correct"] for r in un) / len(un)) if un else "-",
                _f(sum(not r["abstention_correct"] for r in an) / len(an)) if an else "-",
                f"{sum(r['llm_seconds'] + r['judge_seconds'] for r in rs):.1f}",
                f"{sum(r['elapsed_ms'] for r in rs) / len(rs):.0f}" if rs else "-",
            ]  # fmt: skip
            out.append(
                "| " + ("" if not group else f"{g} | ") + " | ".join(cells) + " |"
            )
    return out


_QA_NOTES = [
    "Notes:",
    "- P, R, F1 are macro means over items with non-empty gold answers; items without gold are skipped.",
    "- R@5, R@10 and MRR are means over items with gold support; closed_book has no retrieval (`-`).",
    "- Judge scores ignore 0 (not judged: no reference, or the judge failed); `judge fails` counts failures.",
    "- Judge faithfulness is `-` for closed_book (no context to be faithful to).",
    "- vector_rag and t2c_only prompts carry no question-type line; full keeps its real type hint.",
    "- Items that raised are not scored; `errors` counts them per system.",
]


def _summary(
    rows: list[dict], systems: list[str], suites: list[str], limit: int | None
) -> str:
    L = ["# ThreatGraph evaluation", "", f"Systems: {', '.join(systems)}. Suites: {', '.join(suites)}."
         + (f" Item limit: {limit}." if limit else ""), ""]  # fmt: skip
    for suite in suites:
        rs = [r for r in rows if r["suite"] == suite]
        L += [f"## {suite}", ""]
        if suite == "extraction":
            if not rs or rs[0]["status"] == "missing":
                L += [
                    "| extraction | status |",
                    "|---|---|",
                    "| extraction | missing |",
                ]
            elif rs[0]["status"] == "no_docs":
                L += ["No extracted document had gold techniques."]
            else:
                L += [f"Micro-averaged over {rs[0]['docs_evaluated']} documents.", "",
                      "| variant | P | R | F1 | recall nonliteral |", "|---|---|---|---|---|"]  # fmt: skip
                L += [
                    f"| {r['variant']} | {_f(r['precision'])} | {_f(r['recall'])} | {_f(r['f1'])} | {_f(r['recall_nonliteral'])} |"
                    for r in rs
                ]
        elif suite == "er":
            n = len(rs)
            ok = sum(r["correct"] for r in rs)
            methods: dict[str, int] = defaultdict(int)
            for r in rs:
                methods[r["method"]] += 1
            L += ["| held-out aliases | correct | accuracy | methods |", "|---|---|---|---|",
                  f"| {n} | {ok} | {_f(ok / n) if n else 'n/a'} | "
                  + (", ".join(f"{k}={v}" for k, v in sorted(methods.items())) or "-") + " |",
                  "", ("Note: held-out aliases are removed from the alias index. The vector and LLM steps"
                  " are disabled for this suite because node embeddings were built from the full alias"
                  " lists and would leak the held-out aliases; accuracy is exact, id and fuzzy"
                  " matching only.")]  # fmt: skip
        elif suite == "qa":
            L += _qa_table(rs, systems, None)
            for g in ("template", "org_specific", "post_cutoff"):
                L += ["", f"### qa by {g}", ""] + _qa_table(rs, systems, g)
            L += [""] + _QA_NOTES
        elif suite == "global":
            ok = [r for r in rs if r["status"] == "ok"]
            if not rs:
                L += ["No GLOBAL items."]
            else:
                L += ["Win rate of full vs vector_rag (mean over items; ties 0.5).", "",
                      "| system | n | errors | pairwise judge failures | " + " | ".join(CRITERIA) + " |",
                      "|---|---|---|---|" + "---|" * len(CRITERIA)]  # fmt: skip
                L += ["| full | " + f"{len(ok)} | {len(rs) - len(ok)} | {sum(r['pairwise_failures'] for r in ok)} | "
                      + " | ".join(_f(sum(r["win_rates"][c] for r in ok) / len(ok), 2) if ok else "-" for c in CRITERIA) + " |"]  # fmt: skip
        L.append("")
    total = sum(r.get("llm_seconds", 0) + r.get("judge_seconds", 0) for r in rows)
    L += [f"Total LLM seconds: {total:.1f}", ""]
    return "\n".join(L)


def _jsonable(o: Any) -> Any:
    if isinstance(o, set):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


# ---- entry point ------------------------------------------------------------------


def run_eval(
    settings: Settings,
    *,
    systems: list[str],
    suites: list[str],
    limit: int | None = None,
    out_dir: Path = Path("eval/results"),
    service=None,
    fake: bool = False,
    handwritten: Path = Path("eval/handwritten.jsonl"),
) -> Path:
    """Run ``suites`` for ``systems`` and write the results. ``service`` injects a
    ``ThreatGraphService`` (not closed here); otherwise one is built with ``fake``. The
    ``global`` suite always uses ``full`` and ``vector_rag``. ``limit`` keeps N items
    (round-robin over templates, id order within each), separately for qa and global."""
    systems = check_names(list(systems), ALL_SYSTEMS, "system")
    suites = check_names(list(suites), ALL_SUITES, "suite")
    if service is not None:
        return _run(
            settings, service, systems, suites, limit, Path(out_dir), handwritten
        )
    from src.service import ThreatGraphService

    with ThreatGraphService(settings, fake=fake) as svc:
        return _run(settings, svc, systems, suites, limit, Path(out_dir), handwritten)


def _run(settings, svc, systems, suites, limit, out_dir, handwritten) -> Path:
    db = svc.db
    rows: list[dict] = []
    if "extraction" in suites:
        rows += _suite_extraction(settings)
    if "er" in suites:
        rows += _suite_er(svc, db)
    if "qa" in suites or "global" in suites:
        qa_items, global_items = _load_items(db, handwritten)
        if limit is not None:
            qa_items = stratified_limit(qa_items, limit)
            global_items = stratified_limit(global_items, limit)
        if "qa" in suites:
            built = [_build_system(n, svc) for n in systems]
            rows += _suite_qa(qa_items, built, _hostnames(db), svc)
        if "global" in suites:
            rows += _suite_global(global_items, svc)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_dir / stamp
    n = 0
    while True:
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            n += 1
            run_dir = out_dir / f"{stamp}-{n}"
    (run_dir / "results.jsonl").write_text(
        "".join(
            json.dumps(r, default=_jsonable, ensure_ascii=False) + "\n" for r in rows
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.md").write_text(
        _summary(rows, systems, suites, limit), encoding="utf-8"
    )
    return run_dir
