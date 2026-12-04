from src.ids import ID_PATTERNS, all_ids, extract_ids, id_kind

KINDS = {"cve", "technique", "tactic", "group", "software", "mitigation", "campaign", "cwe", "capec"}


def test_extract_mixed():
    t = "APT29 (G0016) exploited cve-2023-42793 via T1190 and T1566.001; see CWE-77, CAPEC-88, M1032, S0154, C0024, TA0001."
    ids = extract_ids(t)
    assert ids["cve"] == {"CVE-2023-42793"} and ids["technique"] == {"T1190", "T1566.001"}
    assert ids["group"] == {"G0016"} and ids["cwe"] == {"CWE-77"} and ids["tactic"] == {"TA0001"}


def test_no_false_positive():
    assert all_ids("T12345 and XCVE-2020-1 and G00160") == set()
    assert all_ids("xT1190y") == set()


def test_kind():
    assert id_kind("T1566.001") == "technique" and id_kind("foo") is None


def test_lowercase_input_is_normalised():
    ids = extract_ids("cve-2024-3400 and t1566.001 and ta0001 and g0016")
    assert ids["cve"] == {"CVE-2024-3400"}
    assert ids["technique"] == {"T1566.001"}
    assert ids["tactic"] == {"TA0001"}
    assert ids["group"] == {"G0016"}


def test_ta_is_tactic_never_technique():
    ids = extract_ids("TA0001")
    assert ids["tactic"] == {"TA0001"}
    assert ids["technique"] == set()
    assert id_kind("TA0001") == "tactic"


def test_plain_t_number_is_technique_not_tactic():
    ids = extract_ids("T1190")
    assert ids["technique"] == {"T1190"}
    assert ids["tactic"] == set()


def test_subtechnique_requires_dot():
    for text in ("T1566/001", "T1566 .001"):
        ids = extract_ids(text)
        assert ids["technique"] == {"T1566"}
        assert "T1566.001" not in all_ids(text)


def test_empty_text():
    ids = extract_ids("")
    assert set(ids) == KINDS
    assert all(v == set() for v in ids.values())
    assert all_ids("") == set()


def test_all_nine_keys_present_when_some_found():
    ids = extract_ids("CVE-2024-3400")
    assert set(ids) == KINDS
    assert ids["cve"] == {"CVE-2024-3400"} and ids["group"] == set()


def test_id_patterns_keys():
    assert set(ID_PATTERNS) == KINDS


def test_id_kind_full_match_only():
    assert id_kind("T1566.001 extra") is None
    assert id_kind("CVE-2024-3400") == "cve"
    assert id_kind("CWE-77") == "cwe"
    assert id_kind("CAPEC-88") == "capec"
    assert id_kind("S0154") == "software"
    assert id_kind("M1032") == "mitigation"
    assert id_kind("C0024") == "campaign"
    assert id_kind("G0016") == "group"
    assert id_kind("cve-2024-3400") == "cve"
