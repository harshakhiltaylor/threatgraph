"""Citation-marker checking against the retrieved context."""

from __future__ import annotations

import logging
import re

from src.ids import all_ids
from src.retrieve.context import Context

log = logging.getLogger(__name__)

# Only context-key shapes count as citation markers: F1, Q1, P1, C:doc:AA24-193A#3, R:c:0:1.
# Any other bracketed text ([APT29], [1], [here](url)) is prose and is left alone.
_KEY = r"(?:[FQP]\d+|C:[^\[\]\s]+|R:c:\d+:\d+)"
MARKER_RE = re.compile(rf"\[({_KEY})\](?!\()")
_SPACED_MARKER_RE = re.compile(rf" ?\[({_KEY})\](?!\()")


def check_citations(text: str, ctx: Context) -> tuple[list[str], list[str]]:
    """``(valid, invalid)`` marker keys in order of first appearance, each deduped.
    Valid means the key names a context item."""
    keys = {it.key for it in ctx.items}
    valid: list[str] = []
    invalid: list[str] = []
    for m in MARKER_RE.finditer(text):
        k = m.group(1)
        bucket = valid if k in keys else invalid
        if k not in bucket:
            bucket.append(k)
    return valid, invalid


def strip_invalid(text: str, invalid: list[str]) -> str:
    """Remove ``[key]`` markers for invalid keys (and one space before each)."""
    bad = set(invalid)
    if not bad:
        return text
    return _SPACED_MARKER_RE.sub(
        lambda m: "" if m.group(1) in bad else m.group(0), text
    )


def unsupported_ids(text: str, ctx: Context) -> set[str]:
    """Canonical IDs in ``text`` that appear in no context item's ``ids`` or text."""
    known: set[str] = set()
    for it in ctx.items:
        known |= {i.upper() for i in it.ids}
        known |= all_ids(it.text)
    return all_ids(text) - known


def log_unsupported_ids(text: str, ctx: Context) -> None:
    missing = unsupported_ids(text, ctx)
    if missing:
        log.warning("answer mentions IDs absent from the context: %s", sorted(missing))
