import json
from collections import Counter
from pathlib import Path

import pytest

from src.eval.gold import QAItem, load_handwritten, technique_gold

HANDWRITTEN = Path(__file__).resolve().parents[2] / "eval" / "handwritten.jsonl"


def _item(**kw):
    base = {
        "id": "x:001",
        "question": "q?",
        "qtype": "ID_LOOKUP",
        "gold_answers": {"b", "a"},
        "gold_support": {"z", "y"},
        "org_specific": False,
        "post_cutoff": False,
        "template": "t",
    }
    base.update(kw)
    return QAItem(**base)


def test_json_round_trip_sorted_lists():
    it = _item(org_specific=True, post_cutoff=True)
    line = it.to_json()
    d = json.loads(line)
    assert d["gold_answers"] == ["a", "b"] and d["gold_support"] == ["y", "z"]
    assert QAItem.from_json(line) == it
    assert "\n" not in line


def test_to_json_stable():
    assert _item().to_json() == _item(gold_answers={"a", "b"}).to_json()


def test_from_json_missing_field_errors():
    d = json.loads(_item().to_json())
    del d["qtype"]
    with pytest.raises(ValueError, match="qtype"):
        QAItem.from_json(json.dumps(d))


def test_from_json_bad_qtype_errors():
    d = json.loads(_item().to_json())
    d["qtype"] = "NOPE"
    with pytest.raises(ValueError, match="qtype"):
        QAItem.from_json(json.dumps(d))


def test_handwritten_file_30_lines_10_10_10():
    lines = [ln for ln in HANDWRITTEN.read_text().splitlines() if ln.strip()]
    assert len(lines) == 30
    items = load_handwritten(HANDWRITTEN)
    assert Counter(i.qtype for i in items) == {"PROFILE": 10, "CONNECTION": 10, "GLOBAL": 10}
    assert all(i.template == "handwritten" for i in items)
    assert len({i.id for i in items}) == 30
    for i in items:
        assert bool(i.gold_answers) == (i.qtype != "GLOBAL")


def test_load_handwritten_missing_file_empty(tmp_path):
    assert load_handwritten(tmp_path / "nope.jsonl") == []


def test_load_handwritten_names_bad_line(tmp_path):
    p = tmp_path / "h.jsonl"
    good = _item(template="handwritten").to_json()
    p.write_text(good + "\n\n{not json}\n")
    with pytest.raises(ValueError, match=r"line 3"):
        load_handwritten(p)
    p.write_text(good + "\n" + json.dumps({"id": "x"}) + "\n")
    with pytest.raises(ValueError, match=r"line 2"):
        load_handwritten(p)


def test_technique_gold(tmp_settings):
    out = tmp_settings.data_dir / "processed"
    out.mkdir(parents=True)
    (out / "gold_techniques.json").write_text(json.dumps({"AA1": ["T1", "T2"], "AA2": []}))
    assert technique_gold(tmp_settings) == {"AA1": {"T1", "T2"}, "AA2": set()}


def test_technique_gold_missing(tmp_settings):
    with pytest.raises(FileNotFoundError, match="gold_techniques.json"):
        technique_gold(tmp_settings)


BUNDLE = Path(
    "/Users/harshtailor/Desktop/graph-rag/data/raw/attack/2026-12-04/enterprise-attack-20.1.json"
)
_TYPE_BY_PREFIX = {
    "G": "intrusion-set",
    "S": ("malware", "tool"),
    "T": "attack-pattern",
    "C": "campaign",
}
# Display names the handwritten questions use that differ from ATT&CK names.
_QUESTION_NAME = {
    "G0016": "APT29",
    "G0007": "APT28",
    "G0032": "Lazarus Group",
    "G0034": "Sandworm Team",
    "G0010": "Turla",
    "G0096": "APT41",
    "G0046": "FIN7",
    "G0094": "Kimsuky",
    "G0069": "MuddyWater",
    "G1017": "Volt Typhoon",
    "G0102": "Wizard Spider",
    "C0024": "SolarWinds Compromise",
    "S0368": "NotPetya",
    "S0366": "WannaCry",
    "S0446": "Ryuk",
    "S0266": "TrickBot",
    "S0023": "X-Agent",
    "S0154": "Cobalt Strike",
    "S0604": "Industroyer",
    "T1190": "Exploit Public-Facing Application",
}


def test_handwritten_gold_ids_match_attack_bundle():
    """Guards hand edits: each ATT&CK gold ID exists, is live, and is the entity the question
    names (by object name or alias)."""
    if not BUNDLE.exists():
        pytest.skip("ATT&CK bundle not present")
    objs: dict[str, list[dict]] = {}
    for o in json.loads(BUNDLE.read_text(encoding="utf-8"))["objects"]:
        for ref in o.get("external_references", []):
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                objs.setdefault(ref["external_id"], []).append(o)
    problems = []
    for item in load_handwritten(HANDWRITTEN):
        for gid in item.gold_answers:
            if gid[0] not in _TYPE_BY_PREFIX or gid.startswith("CVE-"):
                continue
            want = _TYPE_BY_PREFIX[gid[0]]
            want = (want,) if isinstance(want, str) else want
            cands = [o for o in objs.get(gid, []) if o["type"] in want]
            if not cands:
                problems.append(f"{item.id}: {gid} not found as {want}")
                continue
            o = cands[0]
            if o.get("revoked") or o.get("x_mitre_deprecated"):
                problems.append(f"{item.id}: {gid} revoked/deprecated")
            names = {o["name"], *o.get("aliases", []), *o.get("x_mitre_aliases", [])}
            expected = _QUESTION_NAME.get(gid)
            if expected is None:
                problems.append(f"{item.id}: no expected name registered for {gid}")
            elif expected not in names:
                problems.append(f"{item.id}: {gid} is {sorted(names)}, question says {expected}")
            elif expected not in item.question:
                problems.append(f"{item.id}: question lacks {expected}")
    assert not problems, "\n".join(problems)
