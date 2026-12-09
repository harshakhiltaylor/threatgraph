import pytest

from src.answer.names import annotate_row_ids, candidate_names, normalize_id_names

NAMES = {
    "G0035": ("Dragonfly", {"Energetic Bear", "Crouching Yeti"}),
    "G0016": ("APT29", {"Cozy Bear", "The Dukes", "Sofacy"}),
    "T1068": ("Exploitation for Privilege Escalation", set()),
    "T1190": (
        "Exploit Public-Facing Application",
        {"Exploitation of Public-Facing Application"},
    ),
    "T1021": ("Remote Services", set()),
    "T1566": ("Phishing", set()),
    "T1486": ("Data Encrypted for Impact", set()),
    "TA0040": ("Impact", set()),
    "CVE-2020-1472": ("Zerologon", set()),
    "S0001": ("Shared Tool", set()),
    "S0002": ("Shared Tool", set()),
    "S0003": ("Other Tool", set()),
}


@pytest.mark.parametrize(
    "src",
    [
        "CVE-2020-1472 (CVSS 10.0) is bad.",
        "T1566 (Used by 5 groups) matters.",
        "T1486 (Impact) is the tactic.",
        "T1021 (RDP) is common.",
        "G0016 (Russia) and G0016 (SVR).",
        "T1486 (In 2023) was seen.",
        "S0003 (Shared Tool) is ambiguous.",
        "G0035 (Energetic Bear) and Cozy Bear (G0016).",
        "G0035 (Dragonfly) and Remote Services (T1021) [F1].",
        "Unknown Name (G9999) and T9999 (Bar).",
    ],
)
def test_glosses_and_correct_names_unchanged(src):
    assert normalize_id_names(src, NAMES) == (src, [])


def test_confused_name_after_id():
    text, fixes = normalize_id_names("Actor G0035 (APT29) used it [F1].", NAMES)
    assert text == "Actor G0035 (Dragonfly) used it [F1]."
    assert len(fixes) == 1 and "G0035" in fixes[0]


def test_confused_name_with_slash_tail():
    text, _ = normalize_id_names("G0035 (APT29/SUNBURST) acted.", NAMES)
    assert text == "G0035 (Dragonfly) acted."


def test_t1068_with_t1190_name():
    text, _ = normalize_id_names(
        "T1068 (Exploitation of Public-Facing Application) works.", NAMES
    )
    assert text == "T1068 (Exploitation for Privilege Escalation) works."


def test_name_before_id_confusion():
    assert (
        normalize_id_names("Sofacy (G0035) acted.", NAMES)[0]
        == "Dragonfly (G0035) acted."
    )
    assert normalize_id_names("Sofacy (G0016) acted.", NAMES) == (
        "Sofacy (G0016) acted.",
        [],
    )


def test_name_before_id_keeps_prefix_words():
    text, _ = normalize_id_names("Sandworm and Cozy Bear (G0035) acted.", NAMES)
    assert text == "Sandworm and Dragonfly (G0035) acted."


def test_ambiguous_name_unchanged():
    src = "T1566 (Shared Tool) and G0016 (Shared Tool)."
    assert normalize_id_names(src, NAMES) == (src, [])
    src2 = "S0003 (Shared Tool) x."
    assert normalize_id_names(src2, NAMES) == (src2, [])


def test_backticked_id_confusion():
    text, _ = normalize_id_names("Dragonfly (`G0016`) and `T1068` (Phishing).", NAMES)
    assert (
        text == "APT29 (`G0016`) and `T1068` (Exploitation for Privilege Escalation)."
    )


def test_fenced_block_unchanged():
    src = "```\nG0035 (APT29)\nSofacy (G0035)\n```"
    assert normalize_id_names(src, NAMES) == (src, [])


def test_inline_code_span_and_link_label_unchanged():
    for src in ["Run `G0035 (APT29)` now.", "See [G0035 (APT29)](https://x.test/a)."]:
        assert normalize_id_names(src, NAMES) == (src, [])


def test_prose_outside_protected_still_fixed():
    text, _ = normalize_id_names("```\nx\n```\nG0035 (APT29) here.", NAMES)
    assert text.endswith("G0035 (Dragonfly) here.")


def test_empty_map_noop():
    src = "G0035 (APT29)"
    assert normalize_id_names(src, {}) == (src, [])


def test_candidate_names_collects_and_caps():
    c = candidate_names("G0035 (APT29/SUNBURST) and Sofacy (T1021) and `T1021` (X).")
    assert "apt29" in c and "sofacy" in c
    many = " ".join(f"T1021 (Name{i})" for i in range(300))
    assert len(candidate_names(many)) == 100
    assert candidate_names("```\nG0035 (APT29)\n```") == []


def test_annotate_row_ids_adds_names_once():
    out = annotate_row_ids(
        "cypher: techniques=[T1068, T1190]; x=Remote Services (T1021)", NAMES
    )
    assert "T1068 (Exploitation for Privilege Escalation)" in out
    assert "T1190 (Exploit Public-Facing Application)" in out
    assert "Remote Services (T1021)" in out and "T1021 (" not in out


def test_bold_italic_and_combined_wrappers():
    f = normalize_id_names
    assert f("**G0035** (APT29/SUNBURST) x", NAMES)[0] == "**G0035** (Dragonfly) x"
    assert f("__G0035__ (APT29) x", NAMES)[0] == "__G0035__ (Dragonfly) x"
    assert f("*G0035* (APT29) x", NAMES)[0] == "*G0035* (Dragonfly) x"
    assert f("_G0035_ (APT29) x", NAMES)[0] == "_G0035_ (Dragonfly) x"
    assert f("**`G0035`** (APT29) x", NAMES)[0] == "**`G0035`** (Dragonfly) x"
    assert f("Sofacy (**G0035**) x", NAMES)[0] == "Dragonfly (**G0035**) x"
    assert f("Sofacy (*G0035*) x", NAMES)[0] == "Dragonfly (*G0035*) x"
    assert f("Sofacy (**`G0035`**) x", NAMES)[0] == "Dragonfly (**`G0035`**) x"


def test_emphasised_correct_names_and_no_fuzzy():
    for src in [
        "**G0035** (Dragonfly)",
        "*G0035* (Energetic Bear)",
        "Dragonfly (**G0035**)",
    ]:
        assert normalize_id_names(src, NAMES) == (src, [])
    src = "**T1190** (Exploitation of Public-Facing App)"
    assert normalize_id_names(src, NAMES) == (src, [])
