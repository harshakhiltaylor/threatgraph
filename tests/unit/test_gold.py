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
