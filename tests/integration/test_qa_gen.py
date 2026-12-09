import re
from datetime import date

import pytest

from src.eval.gold import alias_holdout
from src.eval.qa_gen import generate_template_questions

pytestmark = pytest.mark.integration


def _by(items, template):
    return [i for i in items if i.template == template]


def _find(items, template, *needles):
    hits = [i for i in _by(items, template) if all(n in i.question for n in needles)]
    assert len(hits) == 1, (
        template,
        needles,
        [i.question for i in _by(items, template)],
    )
    return hits[0]


def test_templates_have_cypher_gold(db, small_graph):
    items = generate_template_questions(db, n_per_template=5)
    t = {i.template for i in items}
    assert {"cve_weakness", "org_exposure_actor", "unanswerable"} <= t
    assert all(i.gold_answers for i in items if i.template != "unanswerable")
    assert generate_template_questions(db, n_per_template=5) == items  # deterministic


def test_gold_ignores_llm_edges(db, small_graph_with_llm_edge):
    items = generate_template_questions(db, n_per_template=50)
    assert "T1999" not in set().union(*[i.gold_answers | i.gold_support for i in items])
    assert all("T1999" not in i.question for i in items)


def test_exact_gold_per_template(db, small_graph):
    items = generate_template_questions(db, n_per_template=50)

    i = _find(items, "actor_techniques_mitigated", "(G0001)", "(M1030)")
    assert i.gold_answers == {"T1190", "T1133"}
    assert i.gold_support >= {"G0001", "M1030"}
    assert i.qtype == "COVERAGE_GAP" and not i.org_specific
    # G0002's llm-only T1566.001 never shows
    g2 = [
        x for x in _by(items, "actor_techniques_mitigated") if "(G0002)" in x.question
    ]
    assert {frozenset(x.gold_answers) for x in g2} == {frozenset({"T1059.001"})}

    i = _find(items, "kev_ransomware_vendor", "paloaltonetworks")
    assert i.gold_answers == {"CVE-2024-3400"} and i.qtype == "AGGREGATE"
    assert len(_by(items, "kev_ransomware_vendor")) == 1

    i = _find(items, "cve_weakness", "CVE-2024-3400")
    assert i.gold_answers == {"CWE-77"} and i.qtype == "ID_LOOKUP"
    assert i.gold_support == {"CVE-2024-3400", "CWE-77"}
    assert len(_by(items, "cve_weakness")) == 1

    assert _find(items, "cve_enables", "CVE-2024-3400").gold_answers == {
        "T1190",
        "T1059.001",
    }
    assert _find(items, "cve_enables", "CVE-2023-42793").gold_answers == {"T1190"}
    assert _find(items, "cve_enables", "CVE-2023-42793").qtype == "ID_LOOKUP"

    ex = _by(items, "org_exposure_actor")
    assert len(ex) == 1  # G0002's EXPLOITS is llm-only
    assert ex[0].gold_answers == {"fw-01", "fw-02"}
    assert ex[0].org_specific and ex[0].qtype == "EXPOSURE"
    assert ex[0].gold_support >= {"G0001", "CVE-2024-3400"}

    gaps = {
        (
            re.search(r"\((G\d+)\)", x.question).group(1),
            re.search(r"with an? (\w+) analytic", x.question).group(1),
        ): x
        for x in _by(items, "technique_detection_gap")
    }
    assert set(gaps) == {("G0001", "Windows"), ("G0002", "Windows"), ("G0002", "Linux")}
    assert gaps[("G0001", "Windows")].gold_answers == {"T1059.001"}
    assert gaps[("G0002", "Windows")].gold_answers == {"T1059.001", "T1486"}
    assert gaps[("G0002", "Linux")].gold_answers == {"T1486"}
    assert gaps[("G0002", "Linux")].qtype == "COVERAGE_GAP"

    al = {x.question: x for x in _by(items, "actor_alias")}
    assert len(al) == 2
    assert _find(items, "actor_alias", "Cozy Bear").gold_answers == {"G0001"}
    assert _find(items, "actor_alias", "Carbon Spider").gold_answers == {"G0002"}
    assert _find(items, "actor_alias", "Cozy Bear").qtype == "PROFILE"


def test_org_kev_recent_and_post_cutoff(db, small_graph):
    items = generate_template_questions(db, n_per_template=10, cutoff=date(2024, 4, 1))
    rec = _by(items, "org_kev_recent")
    assert rec and all(i.org_specific and i.qtype == "EXPOSURE" for i in rec)
    by_date = {re.search(r"\d{4}-\d{2}-\d{2}", i.question).group(0): i for i in rec}
    assert by_date["2023-10-04"].gold_answers == {"CVE-2024-3400", "CVE-2024-0012"}
    assert not by_date["2023-10-04"].post_cutoff
    assert by_date["2024-04-12"].gold_answers == {"CVE-2024-0012"}
    assert by_date["2024-04-12"].post_cutoff
    # default cutoff 2026-06-01: nothing in the fixture is post-cutoff
    dflt = generate_template_questions(db, n_per_template=10)
    assert not any(i.post_cutoff for i in dflt)


def test_unanswerable_kinds(db, small_graph):
    items = _by(generate_template_questions(db, n_per_template=5), "unanswerable")
    assert len(items) >= 3
    assert all(
        i.qtype == "OUT_OF_SCOPE" and not i.gold_answers and not i.gold_support
        for i in items
    )
    qs = " ".join(i.question for i in items)
    assert "Purple Llama Collective" in qs
    assert "capital of France" in qs
    assert re.search(r"CVE-1999-99999|T0000", qs)


def test_ids_sequential_per_template(db, small_graph):
    items = generate_template_questions(db, n_per_template=50)
    assert len({i.id for i in items}) == len(items)
    for i in items:
        assert re.fullmatch(rf"{i.template}:\d{{3}}", i.id)


def test_n_per_template_caps(db, small_graph):
    items = generate_template_questions(db, n_per_template=1)
    c = {}
    for i in items:
        c[i.template] = c.get(i.template, 0) + 1
    assert all(v == 1 for k, v in c.items() if k != "unanswerable")


def test_alias_holdout(db, small_graph):
    a = alias_holdout(db, frac=0.2, seed=7)
    assert a == alias_holdout(db, frac=0.2, seed=7)
    assert len(a) == 1  # at least 1 of 2 eligible
    assert a[0] in {("Cozy Bear", "G0001"), ("Carbon Spider", "G0002")}
    assert sorted(alias_holdout(db, frac=1.0)) == [
        ("Carbon Spider", "G0002"),
        ("Cozy Bear", "G0001"),
    ]


def test_alias_holdout_empty(db):
    assert alias_holdout(db) == []


def _add_actor(db, uid, name, aliases):
    db.run(
        "CREATE (:ThreatActor {uid: $u, name: $n, aliases: $a})",
        u=uid,
        n=name,
        a=aliases,
    )


def test_shared_alias_skipped_everywhere(db, small_graph):
    _add_actor(
        db, "G0003", "Shadow Crew", ["Shadow Crew", "Cozy Bear"]
    )  # shared with G0001
    items = generate_template_questions(db, n_per_template=50)
    assert not [i for i in _by(items, "actor_alias") if "Cozy Bear" in i.question]
    assert _find(items, "actor_alias", "Carbon Spider").gold_answers == {"G0002"}
    assert ("Cozy Bear", "G0001") not in alias_holdout(db, frac=1.0)
    assert ("Cozy Bear", "G0003") not in alias_holdout(db, frac=1.0)


def test_case_only_alias_variant_skipped(db, small_graph):
    _add_actor(
        db, "G0004", "Night Owl", ["Night Owl", "NIGHT OWL", "night-owl", "Hoot"]
    )
    items = generate_template_questions(db, n_per_template=50)
    qs = [i.question for i in _by(items, "actor_alias")]
    assert not any("NIGHT OWL" in q or "night-owl" in q for q in qs)
    assert any("Hoot" in q for q in qs)
    assert all(a != "NIGHT OWL" for a, _ in alias_holdout(db, frac=1.0))
