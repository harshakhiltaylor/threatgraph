from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.loader import normalize_batch

A = ("ThreatActor", "G0016")
T = ("Technique", "T1190")


def test_nodes_merged_per_label_uid():
    b = GraphBatch(
        [
            NodeRow(
                "ThreatActor",
                "G0016",
                {"name": "", "aliases": ["Cozy Bear", "APT29"], "x": None},
            ),
            NodeRow("Technique", "G0016", {"name": "same uid, other label"}),
            NodeRow(
                "ThreatActor",
                "G0016",
                {"name": "APT29", "aliases": ["cozy bear", "Nobelium"], "x": 0},
            ),
            NodeRow(
                "ThreatActor",
                "G0016",
                {"name": "Other", "x": 5, "reported_descriptions": ["A", "a", "b"]},
            ),
        ],
        [],
    )
    out = normalize_batch(b)
    assert [(n.label, n.uid) for n in out.nodes] == [
        ("ThreatActor", "G0016"),
        ("Technique", "G0016"),
    ]
    ta = out.nodes[0].props
    assert ta["name"] == "APT29"  # first non-empty wins
    assert ta["x"] == 0  # 0 is a value, not empty
    assert ta["aliases"] == [
        "Cozy Bear",
        "APT29",
        "Nobelium",
    ]  # case-insensitive, first spelling
    assert ta["reported_descriptions"] == ["A", "b"]


def test_single_node_list_props_deduped_and_input_untouched():
    props = {"aliases": ["X", "x", "Y"]}
    out = normalize_batch(GraphBatch([NodeRow("Product", "p", props)], []))
    assert out.nodes[0].props["aliases"] == ["X", "Y"]
    assert props == {"aliases": ["X", "x", "Y"]}


def test_edges_deduped_per_type_src_dst_source():
    b = GraphBatch(
        [],
        [
            EdgeRow("USES", A, T, "llm", {"procedure": "first"}, 0.5, ("c#1",)),
            EdgeRow("USES", A, T, "attack", {"procedure": "auth"}),
            EdgeRow("USES", A, T, "llm", {"procedure": "second"}, 0.9, ("c#2", "c#1")),
            EdgeRow(
                "ENABLES", ("Vulnerability", "CVE-1"), T, "ctid", {"mapping_type": "a"}
            ),
            EdgeRow(
                "ENABLES", ("Vulnerability", "CVE-1"), T, "ctid", {"mapping_type": "b"}
            ),
        ],
    )
    out = normalize_batch(b)
    assert len(out.edges) == 3
    llm = out.edges[0]
    assert (llm.source, llm.props, llm.confidence, llm.evidence) == (
        "llm",
        {"procedure": "first"},
        0.9,
        ("c#1", "c#2"),
    )
    assert out.edges[1].source == "attack"
    assert out.edges[2].props == {"mapping_type": "a"}


def test_normalize_is_idempotent():
    b = GraphBatch(
        [
            NodeRow("Product", "p", {"aliases": ["a", "A"]}),
            NodeRow("Product", "p", {"name": "n"}),
        ],
        [EdgeRow("AFFECTS", ("Vulnerability", "v"), ("Product", "p"), "kev")] * 2,
    )
    once = normalize_batch(b)
    assert normalize_batch(once) == once
