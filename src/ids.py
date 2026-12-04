"""Canonical ID extraction and normalisation for ATT&CK, CVE, CWE and CAPEC IDs.

Pure Python: no DB or network. Patterns are case-insensitive and word-bounded;
matches are returned in canonical upper case.
"""

from __future__ import annotations

import re

_NOT_ALNUM_BEFORE = r"(?<![A-Za-z0-9])"
_NOT_ALNUM_AFTER = r"(?![A-Za-z0-9])"
# A trailing ".<digit>" means the ID is malformed (e.g. T1566.0011, T1190.5), so reject it.
_NOT_DOT_DIGIT_AFTER = r"(?!\.\d)"


def _pat(body: str, trailing: str = _NOT_ALNUM_AFTER) -> re.Pattern[str]:
    # re.ASCII keeps \d and IGNORECASE ASCII-only (rejects e.g. Arabic-Indic digits and U+017F).
    return re.compile(_NOT_ALNUM_BEFORE + body + trailing, re.IGNORECASE | re.ASCII)


ID_PATTERNS: dict[str, re.Pattern[str]] = {
    "cve": _pat(r"CVE-\d{4}-\d{4,7}"),
    "technique": _pat(r"T\d{4}(?:\.\d{3})?", _NOT_ALNUM_AFTER + _NOT_DOT_DIGIT_AFTER),
    "tactic": _pat(r"TA\d{4}"),
    "group": _pat(r"G\d{4}"),
    "software": _pat(r"S\d{4}"),
    "mitigation": _pat(r"M\d{4}"),
    "campaign": _pat(r"C\d{4}"),
    "cwe": _pat(r"CWE-\d{1,5}"),
    "capec": _pat(r"CAPEC-\d{1,5}"),
}


def extract_ids(text: str) -> dict[str, set[str]]:
    """Return every ID in ``text``, grouped by kind. All nine keys are always present."""
    found: dict[str, set[str]] = {kind: set() for kind in ID_PATTERNS}
    for kind, pattern in ID_PATTERNS.items():
        for match in pattern.finditer(text):
            found[kind].add(match.group(0).upper())
    return found


def all_ids(text: str) -> set[str]:
    """Return every ID in ``text`` as one flat set, regardless of kind."""
    return set().union(*extract_ids(text).values())


def id_kind(uid: str) -> str | None:
    """Return the kind of ``uid`` if the whole string is a single ID, else None."""
    # No .upper() here: Unicode upper-casing can map non-ASCII letters (U+017F -> "S").
    # The patterns are already case-insensitive and ASCII-only.
    for kind, pattern in ID_PATTERNS.items():
        if pattern.fullmatch(uid):
            return kind
    return None
