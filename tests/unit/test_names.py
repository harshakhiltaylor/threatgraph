from src.answer.names import annotate_row_ids, normalize_id_names

NAMES = {
    "G0035": ("Dragonfly", {"Energetic Bear", "Crouching Yeti"}),
    "G0016": ("APT29", {"Cozy Bear", "The Dukes"}),
    "T1068": ("Exploitation for Privilege Escalation", set()),
    "T1190": ("Exploit Public-Facing Application", set()),
    "T1021": ("Remote Services", set()),
}


def test_wrong_name_after_id_is_replaced():
    text, fixes = normalize_id_names(
        "Actor G0035 (APT29/SUNBURST) used it [F1].", NAMES
    )
    assert text == "Actor G0035 (Dragonfly) used it [F1]."
    assert len(fixes) == 1 and "G0035" in fixes[0]


def test_correct_name_unchanged():
    src = "G0035 (Dragonfly) and Remote Services (T1021) [F1]."
    assert normalize_id_names(src, NAMES) == (src, [])


def test_alias_accepted():
    src = "G0035 (Energetic Bear) and Cozy Bear (G0016)."
    assert normalize_id_names(src, NAMES) == (src, [])


def test_name_before_id_replaced():
    text, fixes = normalize_id_names(
        "It used Exploit Public-Facing Application (T1068) here.", NAMES
    )
    assert text == "It used Exploitation for Privilege Escalation (T1068) here."
    assert fixes


def test_name_before_id_keeps_prefix_words():
    text, _ = normalize_id_names("Sandworm and Dragonfly (G0016) acted.", NAMES)
    assert text == "Sandworm and APT29 (G0016) acted."


def test_backticked_ids():
    text, _ = normalize_id_names(
        "Wrong Name (`T1021`) and `T1068` (Public stuff).", NAMES
    )
    assert (
        text
        == "Remote Services (`T1021`) and `T1068` (Exploitation for Privilege Escalation)."
    )


def test_unknown_id_untouched():
    src = "Foo (G9999) and T9999 (Bar)."
    assert normalize_id_names(src, NAMES) == (src, [])


def test_empty_map_noop():
    src = "G0035 (APT29)"
    assert normalize_id_names(src, {}) == (src, [])


def test_annotate_row_ids_adds_names_once():
    out = annotate_row_ids(
        "cypher: techniques=[T1068, T1190]; x=Remote Services (T1021)", NAMES
    )
    assert "T1068 (Exploitation for Privilege Escalation)" in out
    assert "T1190 (Exploit Public-Facing Application)" in out
    assert "Remote Services (T1021)" in out and "T1021 (" not in out
