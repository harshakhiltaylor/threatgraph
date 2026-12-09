import json
from pathlib import Path

from src.graphmodel import GraphBatch, NodeRow
from src.ingest.aliases import (
    CATEGORY_TO_SECTOR,
    MispActor,
    misp_enrichment,
    normalize_name,
    parse_misp_actors,
)
from src.ingest.inventory import generate_inventory

FIX = Path(__file__).parent.parent / "fixtures"


def _attack(*groups):
    return GraphBatch(
        [
            NodeRow("ThreatActor", uid, {"name": n, "aliases": a})
            for uid, n, a in groups
        ],
        [],
    )


def test_normalize():
    assert normalize_name("APT 29") == normalize_name("apt-29") == "apt29"


def test_normalize_suffixes_and_empty():
    assert normalize_name("Lazarus Group") == "lazarus"
    assert normalize_name("Foo Team") == "foo"
    assert normalize_name("Bar APT") == "bar"
    # a bare suffix word is a name, not a suffix
    assert normalize_name("APT") == "apt"
    assert normalize_name("Group") == "group"
    assert normalize_name("APT Group") == "apt"
    # nothing alphanumeric -> empty, and empty never matches anything
    assert normalize_name("!!!") == ""


def test_parse_misp_actors():
    actors = {a.name: a for a in parse_misp_actors(FIX / "misp_actors_mini.json")}
    a = actors["APT29"]
    assert a.country == "RU" and "Nobelium" in a.synonyms
    assert a.target_categories == ["Government", "Private sector"]
    assert actors["Hellsing"].synonyms == []


def test_misp_merges_into_attack_group():
    attack = GraphBatch(
        [NodeRow("ThreatActor", "G0016", {"name": "APT29", "aliases": ["Cozy Bear"]})],
        [],
    )
    b = misp_enrichment(parse_misp_actors(FIX / "misp_actors_mini.json"), attack)
    g = next(n for n in b.nodes if n.uid == "G0016")
    assert "NOBELIUM" in {a.upper() for a in g.props["aliases"]}
    assert set(g.props) == {"aliases"}
    assert "APT29" not in g.props["aliases"] and "COZY BEAR" in {
        a.upper() for a in g.props["aliases"]
    }
    assert ("Country", "country:RU") in {
        e.dst for e in b.edges if e.type == "ORIGINATES_FROM"
    }
    assert {e.dst for e in b.edges if e.type == "TARGETS" and e.src[1] == "G0016"} == {
        ("Sector", "sector:government-facilities"),
        ("Sector", "sector:other"),
    }
    assert all(e.source == "misp" for e in b.edges)
    assert NodeRow("Country", "country:RU", {"name": "Russian Federation"}) in b.nodes
    assert NodeRow("Sector", "sector:other", {"name": "Other"}) in b.nodes


def test_primary_name_wins_over_conflicting_synonyms():
    attack = _attack(("G0032", "Lazarus Group", []), ("G0082", "APT38", []))
    actors = [
        a
        for a in parse_misp_actors(FIX / "misp_actors_mini.json")
        if a.name == "Lazarus Group"
    ]
    b = misp_enrichment(actors, attack)
    g = next(n for n in b.nodes if n.uid == "G0032")
    assert "APT38" not in g.props["aliases"] and "APT 38" not in g.props["aliases"]
    assert (
        "Hidden Cobra" in g.props["aliases"]
        and "Lazarus Group" not in g.props["aliases"]
    )
    assert not [n for n in b.nodes if n.uid == "G0082"]
    assert ("Country", "country:KP") in {e.dst for e in b.edges}


def test_synonyms_hitting_two_groups_skipped():
    attack = _attack(("G1", "Alpha", []), ("G2", "Beta", []))
    b = misp_enrichment(
        [MispActor("Unrelated", ["Alpha", "Beta"], "RU", ["Government"])], attack
    )
    assert b.nodes == [] and b.edges == []


def test_primary_name_hitting_two_groups_skipped():
    attack = _attack(("G1", "Alpha", []), ("G2", "Beta", ["Alpha"]))
    b = misp_enrichment([MispActor("Alpha", [], "RU", ["Government"])], attack)
    assert b.nodes == [] and b.edges == []


def test_synonym_decides_when_primary_misses():
    attack = _attack(("G1", "Alpha", []))
    b = misp_enrichment([MispActor("Unrelated", ["alpha"], None, [])], attack)
    assert [n.uid for n in b.nodes] == ["G1"]


def test_unmatched_actor_becomes_node_with_edges():
    attack = _attack(("G0016", "APT29", []))
    actors = [
        a
        for a in parse_misp_actors(FIX / "misp_actors_mini.json")
        if a.name == "Hellsing"
    ]
    b = misp_enrichment(actors, attack)
    n = next(n for n in b.nodes if n.label == "ThreatActor")
    assert (
        n.uid == "ta:hellsing"
        and n.props["name"] == "Hellsing"
        and n.props["from_misp"] is True
    )
    assert n.props["aliases"] == []
    assert ("ThreatActor", "ta:hellsing") in {
        e.src for e in b.edges if e.type == "ORIGINATES_FROM"
    }
    assert ("Country", "country:CN") in {e.dst for e in b.edges}
    assert ("Sector", "sector:government-facilities") in {
        e.dst for e in b.edges if e.type == "TARGETS"
    }


def test_invalid_country_no_edge_and_unknown_category_other():
    actors = [MispActor("Zed", ["Z"], "XX", ["Totally Unknown"])]
    b = misp_enrichment(actors, _attack())
    assert not [e for e in b.edges if e.type == "ORIGINATES_FROM"]
    assert not [n for n in b.nodes if n.label == "Country"]
    assert [e.dst for e in b.edges if e.type == "TARGETS"] == [
        ("Sector", "sector:other")
    ]


def test_country_name_fallback_and_target_dedupe():
    actors = [
        MispActor(
            "Zed", [], "Iran", ["Government", "Government institutions", "Finance"]
        )
    ]
    b = misp_enrichment(actors, _attack())
    assert ("Country", "country:IR") in {e.dst for e in b.edges}
    t = [e.dst[1] for e in b.edges if e.type == "TARGETS"]
    assert (
        sorted(t)
        == sorted(set(t))
        == ["sector:financial-services", "sector:government-facilities"]
    )


def test_category_map_values_are_sectors():
    from src.graphmodel import SECTORS

    assert set(CATEGORY_TO_SECTOR.values()) <= set(SECTORS)


def test_real_shape_roundtrip(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"values": [{"value": "X", "meta": {}}]}))
    a = parse_misp_actors(p)[0]
    assert a == MispActor("X", [], None, [])


def test_inventory_deterministic():
    prods = [
        {"uid": f"cpe:v:p{i}", "name": f"p{i}", "kev_cve_count": i % 2}
        for i in range(20)
    ]
    a, rows_a = generate_inventory(prods, 10, 7)
    _b, rows_b = generate_inventory(prods, 10, 7)
    assert rows_a == rows_b and all(
        n.props["synthetic"] for n in a.nodes if n.label == "Asset"
    )


def test_inventory_kev_share_unique_hostnames_and_runs():
    prods = [
        {
            "uid": f"cpe:v:p{i}",
            "name": f"p{i}",
            "kev_cve_count": i % 2,
            **({"versions": ["1.0", "2.0"]} if i == 3 else {}),
        }
        for i in range(20)
    ]
    batch, rows = generate_inventory(prods, 60, 7)
    assert len(rows) == 60 and len({r["hostname"] for r in rows}) == 60
    kev = {p["uid"] for p in prods if p["kev_cve_count"] > 0}
    share = sum(r["product_uid"] in kev for r in rows) / 60
    assert 0.6 <= share <= 0.8
    assert {n.uid for n in batch.nodes} == {f"asset:{r['hostname']}" for r in rows}
    assert all(n.label == "Asset" for n in batch.nodes)
    assert (
        all(e.type == "RUNS" and e.source == "org" for e in batch.edges)
        and len(batch.edges) == 60
    )
    assert set(rows[0]) == {
        "hostname",
        "role",
        "criticality",
        "internet_facing",
        "product_uid",
        "product_name",
        "version",
    }
    for e in batch.edges:
        if e.dst[1] == "cpe:v:p3":
            assert e.props["version"] in {"1.0", "2.0"}
        else:
            assert "version" not in e.props
    assert {r["criticality"] for r in rows} <= {"low", "medium", "high", "critical"}
    assert all(isinstance(r["internet_facing"], bool) for r in rows)
