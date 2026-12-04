import dataclasses

import pytest

from src.graphmodel import SECTORS, EdgeRow, GraphBatch, NodeRow, slug
from src.ingest.loader import load_batch
from src.schema import LABELS, REL_TYPES


def test_slug():
    assert slug("Volt Typhoon / BRONZE SILHOUETTE") == "volt-typhoon-bronze-silhouette"


def test_unknown_label_rejected():
    with pytest.raises(ValueError):
        load_batch(None, GraphBatch([NodeRow("Evil`) DETACH DELETE n//", "x", {})], []))


def test_unknown_rel_type_rejected():
    e = EdgeRow("EVIL`", ("Technique", "a"), ("Technique", "b"), "attack")
    with pytest.raises(ValueError):
        load_batch(None, GraphBatch([], [e]))


def test_unknown_edge_endpoint_label_rejected():
    e = EdgeRow("USES", ("Nope", "a"), ("Technique", "b"), "attack")
    with pytest.raises(ValueError):
        load_batch(None, GraphBatch([], [e]))


def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        NodeRow("Tactic", "TA0001", {}).uid = "x"  # type: ignore[misc]


def test_batch_extend_and_counts():
    a = GraphBatch([NodeRow("Tactic", "TA1", {})], [])
    b = GraphBatch(
        [NodeRow("Tactic", "TA2", {})],
        [EdgeRow("IN_TACTIC", ("Technique", "T1"), ("Tactic", "TA2"), "attack")],
    )
    assert a.extend(b) is a
    assert a.counts() == {"Tactic": 2, "IN_TACTIC": 1}


def test_sectors():
    assert len(SECTORS) == 18
    assert SECTORS["healthcare-public-health"] == "Healthcare and Public Health"
    assert SECTORS["water"] == "Water and Wastewater Systems"
    assert {"education", "other", "dams", "nuclear"} <= set(SECTORS)


def test_whitelists():
    assert len(LABELS) == 20
    assert len(REL_TYPES) == 25
