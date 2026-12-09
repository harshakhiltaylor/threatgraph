import pytest

from src.eval.metrics import set_prf
from src.extract.extractor import ExtractionStats
from src.extract.models import (
    ChunkExtraction,
    ExtractedBehavior,
    ExtractedEntity,
    ExtractedRelation,
)
from src.extract.pipeline import SKIP_HEADINGS, pick_describes
from src.extract.resolver import TYPE_TO_LABEL, Resolution
from src.extract.technique_linker import LinkedBehavior
from src.extract.writer import CONFIDENCE, extraction_batch
from src.graphmodel import slug

# (casefolded name, label) -> resolution method; anything absent resolves as "new"
_METHODS = {
    ("apt29", "ThreatActor"): "alias",
    ("cozy bear", "ThreatActor"): "embedding",
    ("cobalt strike", "Software"): "id",
}


def fake_resolve(name: str, type: str, description: str = "") -> Resolution | None:
    label = TYPE_TO_LABEL[type]
    if name.casefold() == "unknown thing":
        return None
    if label == "Sector":
        return Resolution(f"sector:{slug(name)}", label, "fixed", 1.0)
    if label == "Country":
        return Resolution("country:RU", label, "fixed", 1.0)
    method = _METHODS.get((name.casefold(), label), "new")
    prefix = {"ThreatActor": "ta:", "Software": "sw:", "Campaign": "camp:"}.get(
        label, "x:"
    )
    return Resolution(
        f"{prefix}{slug(name)}", label, method, 1.0 if method != "new" else 0.0
    )


def ent(name, type, description="d"):
    return ExtractedEntity(name=name, type=type, description=description)


def rel(source, type, target, confidence="high", evidence="e"):
    return ExtractedRelation(
        source=source,
        type=type,
        target=target,
        evidence=evidence,
        confidence=confidence,
    )


def beh(actor, behavior="exploited a web app", evidence="ev"):
    return ExtractedBehavior(
        actor_or_software=actor, behavior=behavior, evidence=evidence
    )


def ex(entities=(), relations=(), behaviors=()):
    return ChunkExtraction(
        entities=list(entities), relations=list(relations), behaviors=list(behaviors)
    )


def nodes_by_uid(b):
    return {n.uid: n for n in b.nodes}


# --- brief tests (F4: module-level fake_resolve) ---


def test_set_prf():
    p = set_prf({"a", "b"}, {"b", "c"})
    assert (p.tp, p.fp, p.fn) == (1, 1, 1) and p.f1 == pytest.approx(0.5)


def test_set_prf_empty_pred():
    p = set_prf(set(), {"a"})
    assert (p.precision, p.recall, p.f1, p.fn) == (0.0, 0.0, 0.0, 1)


def test_writer_drops_invalid_pairs(chunk_fixture):
    e = ChunkExtraction(
        entities=[
            ExtractedEntity(name="APT29", type="ThreatActor", description="d"),
            ExtractedEntity(name="healthcare", type="Sector", description=""),
        ],
        relations=[
            ExtractedRelation(
                source="healthcare",
                type="USES",
                target="APT29",
                evidence="e",
                confidence="low",
            ),
            ExtractedRelation(
                source="APT29",
                type="TARGETS",
                target="healthcare",
                evidence="e",
                confidence="high",
            ),
        ],
        behaviors=[],
    )
    b = extraction_batch(chunk_fixture, e, fake_resolve, [])
    rels = [(e.type, e.src[0], e.dst[0]) for e in b.edges if e.type != "MENTIONS"]
    assert rels == [("TARGETS", "ThreatActor", "Sector")] and all(
        e.source == "llm" for e in b.edges
    )


# --- relation edge details ---


def test_invalid_pairs_counted_and_relation_props(chunk_fixture):
    st = ExtractionStats()
    e = ex(
        [ent("APT29", "ThreatActor"), ent("healthcare", "Sector", "")],
        [
            rel("healthcare", "USES", "APT29", "low"),
            rel("APT29", "TARGETS", "healthcare", "medium", "ev"),
        ],
    )
    b = extraction_batch(chunk_fixture, e, fake_resolve, [], stats=st)
    assert st.invalid_pairs == 1
    (t,) = [x for x in b.edges if x.type == "TARGETS"]
    assert t.confidence == CONFIDENCE["medium"] == 0.7
    assert t.evidence == (chunk_fixture.uid,) and t.props["evidence_text"] == "ev"


def test_valid_pair_matrix(chunk_fixture):
    e = ex(
        [
            ent("APT29", "ThreatActor"),
            ent("Op Ghost", "Campaign"),
            ent("Cobalt Strike", "Tool"),
            ent("CVE-2023-42793", "Vulnerability"),
            ent("Russia", "Country", ""),
        ],
        [
            rel("APT29", "USES", "Cobalt Strike"),
            rel("Op Ghost", "EXPLOITS", "CVE-2023-42793"),
            rel("Op Ghost", "ATTRIBUTED_TO", "APT29"),
            rel("APT29", "ORIGINATES_FROM", "Russia"),
            rel(
                "Cobalt Strike", "TARGETS", "Russia"
            ),  # software cannot TARGET: invalid
            rel("APT29", "ATTRIBUTED_TO", "Op Ghost"),  # wrong direction: invalid
        ],
    )
    st = ExtractionStats()
    b = extraction_batch(chunk_fixture, e, fake_resolve, [], stats=st)
    rels = sorted((x.type, x.src[0], x.dst[0]) for x in b.edges if x.type != "MENTIONS")
    assert rels == [
        ("ATTRIBUTED_TO", "Campaign", "ThreatActor"),
        ("EXPLOITS", "Campaign", "Vulnerability"),
        ("ORIGINATES_FROM", "ThreatActor", "Country"),
        ("USES", "ThreatActor", "Software"),
    ]
    assert st.invalid_pairs == 2


def test_mentions_to_every_resolved_entity(chunk_fixture):
    e = ex(
        [
            ent("APT29", "ThreatActor"),
            ent("unknown thing", "Tool"),
            ent("Russia", "Country"),
        ]
    )
    b = extraction_batch(chunk_fixture, e, fake_resolve, [])
    ms = sorted(x.dst for x in b.edges if x.type == "MENTIONS")
    assert ms == [("Country", "country:RU"), ("ThreatActor", "ta:apt29")]
    assert all(
        x.src == ("Chunk", chunk_fixture.uid) and x.source == "llm" for x in b.edges
    )


# --- node rows (F1, F8) ---


def test_new_entity_node_props(chunk_fixture):
    b = extraction_batch(
        chunk_fixture,
        ex([ent("Raspberry Robin", "Malware", "a worm")]),
        fake_resolve,
        [],
    )
    n = nodes_by_uid(b)["sw:raspberry-robin"]
    assert n.label == "Software"
    assert n.props == {
        "extracted": True,
        "name": "Raspberry Robin",
        "kind": "malware",
        "reported_descriptions": ["a worm"],
    }


def test_non_new_emits_only_reported_descriptions(chunk_fixture):
    e = ex(
        [
            ent("APT29", "ThreatActor", "Russian SVR actor"),
            ent("Cozy Bear", "ThreatActor", "same"),
        ]
    )
    nodes = nodes_by_uid(extraction_batch(chunk_fixture, e, fake_resolve, []))
    assert nodes["ta:apt29"].props == {"reported_descriptions": ["Russian SVR actor"]}
    assert nodes["ta:cozy-bear"].props == {"reported_descriptions": ["same"]}


def test_empty_description_not_appended(chunk_fixture):
    e = ex([ent("APT29", "ThreatActor", "  "), ent("Raspberry Robin", "Malware", "")])
    nodes = nodes_by_uid(extraction_batch(chunk_fixture, e, fake_resolve, []))
    assert "ta:apt29" not in nodes  # existing node, nothing to append
    assert "reported_descriptions" not in nodes["sw:raspberry-robin"].props
    assert nodes["sw:raspberry-robin"].props["extracted"] is True


def test_fixed_resolution_bare_node(chunk_fixture):
    e = ex(
        [ent("healthcare", "Sector", "hospitals"), ent("Russia", "Country", "origin")]
    )
    nodes = nodes_by_uid(extraction_batch(chunk_fixture, e, fake_resolve, []))
    assert (
        nodes["sector:healthcare"].props == {}
        and nodes["sector:healthcare"].label == "Sector"
    )
    assert nodes["country:RU"].props == {}


# --- behaviours ---


def test_uses_technique_from_linked_behaviors(chunk_fixture):
    b1 = beh("APT29", "exploited a public web app", "exploited CVE-2023-42793")
    b2 = beh("APT29", "nothing linked", "x")
    e = ex([ent("APT29", "ThreatActor")], behaviors=[b1, b2])
    linked = [LinkedBehavior(b1, ["T1190", "T1133"], "why"), LinkedBehavior(b2, [], "")]
    b = extraction_batch(chunk_fixture, e, fake_resolve, linked)
    uses = sorted((x.src, x.dst) for x in b.edges if x.type == "USES")
    assert uses == [
        (("ThreatActor", "ta:apt29"), ("Technique", "T1133")),
        (("ThreatActor", "ta:apt29"), ("Technique", "T1190")),
    ]
    for x in b.edges:
        if x.type == "USES":
            assert x.source == "llm" and x.confidence == 0.7
            assert x.evidence == (chunk_fixture.uid,)
            assert x.props["evidence_text"] == "exploited CVE-2023-42793"


def test_behavior_actor_resolved_outside_entities(chunk_fixture):
    b1 = beh("Cobalt Strike", "beacons over HTTPS")
    b = extraction_batch(
        chunk_fixture,
        ex(behaviors=[b1]),
        fake_resolve,
        [LinkedBehavior(b1, ["T1071.001"], "")],
    )
    uses = [(x.src, x.dst) for x in b.edges if x.type == "USES"]
    assert uses == [(("Software", "sw:cobalt-strike"), ("Technique", "T1071.001"))]


def test_generic_behavior_actor_skipped(chunk_fixture):
    st = ExtractionStats()
    b1 = beh("the threat actors")
    b2 = beh(
        "Brand New Gang"
    )  # resolves only as "new" and is not an entity: unresolved
    linked = [LinkedBehavior(b1, ["T1190"], ""), LinkedBehavior(b2, ["T1486"], "")]
    b = extraction_batch(
        chunk_fixture, ex(behaviors=[b1, b2]), fake_resolve, linked, stats=st
    )
    assert [x for x in b.edges if x.type == "USES"] == []
    assert st.dropped_generic_behavior == 2


def test_technique_named_tool_skipped(chunk_fixture):
    st = ExtractionStats()
    b1 = beh("PowerShell", "ran scripts")
    e = ex(
        [ent("APT29", "ThreatActor"), ent("PowerShell", "Tool", "shell")],
        [rel("APT29", "USES", "PowerShell")],
        [b1],
    )
    b = extraction_batch(
        chunk_fixture,
        e,
        fake_resolve,
        [LinkedBehavior(b1, ["T1059.001"], "")],
        stats=st,
        technique_names=frozenset({"powershell"}),
    )
    assert "sw:powershell" not in nodes_by_uid(b)
    assert all(
        x.dst[1] != "sw:powershell" and x.src[1] != "sw:powershell" for x in b.edges
    )
    assert st.skipped_technique_named_tool == 1


# --- pipeline helpers ---


@pytest.mark.parametrize(
    "heading",
    [
        "Trademark Recognition",
        "DISCLAIMER",
        "Acknowledgements",
        "References",
        "Resources",
        "Contact Information",
        "Revisions",
        "About This Document",
        "Purpose",
        "Additional Resources",
    ],
)
def test_skip_headings_match(heading):
    assert SKIP_HEADINGS.search(heading)


@pytest.mark.parametrize(
    "heading",
    [
        "Technical Details",
        "Initial Access",
        "Mitigations",
        "Appendix: Patch Information and Additional Resources for Top Exploited Vulnerabilities",
        "Resource Development",
    ],
)
def test_skip_headings_keep_content(heading):
    assert not SKIP_HEADINGS.search(heading)


def test_pick_describes_most_mentions_then_smallest_uid():
    counts = {
        ("ThreatActor", "ta:zeta"): 3,
        ("Campaign", "C0024"): 3,
        ("ThreatActor", "G0016"): 1,
    }
    assert pick_describes(counts) == ("Campaign", "C0024")
    assert pick_describes({("ThreatActor", "G0016"): 2, ("Campaign", "C0024"): 1}) == (
        "ThreatActor",
        "G0016",
    )
    assert pick_describes({}) is None


# --- review fix round 1 ---


def test_set_prf_empty_vs_empty_is_perfect():
    p = set_prf(set(), set())
    assert (p.precision, p.recall, p.f1) == (1.0, 1.0, 1.0)


def test_set_prf_pred_without_gold_has_zero_precision():
    p = set_prf({"a"}, set())
    assert p.precision == 0.0 and p.fp == 1 and p.f1 == 0.0


def test_new_resolution_with_existing_uid_only_appends_description(chunk_fixture):
    e = ex(
        [
            ent("Raspberry Robin", "Malware", "a worm"),
            ent("PowerShell", "Tool", "shell"),
        ]
    )
    b = extraction_batch(
        chunk_fixture,
        e,
        fake_resolve,
        [],
        technique_names=frozenset({"powershell"}),
        exists=lambda label, uid: uid in {"sw:raspberry-robin", "sw:powershell"},
    )
    nodes = nodes_by_uid(b)
    assert nodes["sw:raspberry-robin"].props == {"reported_descriptions": ["a worm"]}
    # an existing node is never skipped as a technique-named tool
    assert nodes["sw:powershell"].props == {"reported_descriptions": ["shell"]}


def test_sector_other_is_seeded_with_a_name():
    from src.ingest.pipeline import reference_nodes

    rows = {n.uid: n for n in reference_nodes().nodes}
    assert rows["sector:other"].props == {"name": "Other"}


def test_transport_failures_only():
    from src.extract.pipeline import is_transport_failure
    from src.llm import LLMFailure

    assert is_transport_failure(LLMFailure("timeout", "ConnectError: refused"))
    assert is_transport_failure(
        LLMFailure("http_error", "HTTP 500: model runner crashed")
    )
    assert is_transport_failure(LLMFailure("http_error", "malformed Ollama reply: x"))
    assert not is_transport_failure(
        LLMFailure("http_error", "HTTP 400: context length exceeded")
    )
    assert not is_transport_failure(
        LLMFailure("http_error", "HTTP 413: payload too large")
    )
    # 404: model not pulled / wrong endpoint fails the whole run
    assert is_transport_failure(
        LLMFailure("http_error", 'HTTP 404: {"error":"model not found"}')
    )
    assert not is_transport_failure(LLMFailure("invalid_json", "bad"))
