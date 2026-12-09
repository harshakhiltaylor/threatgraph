"""ID-to-name grounding: a batched name lookup, row annotation and a deterministic
post-answer normaliser that replaces names the model attached to the wrong canonical ID."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import TYPE_CHECKING

from src.ids import ID_PATTERNS, id_kind
from src.ingest.aliases import normalize_name

if TYPE_CHECKING:
    from src.db import GraphDB

log = logging.getLogger(__name__)

NameMap = dict[str, tuple[str, set[str]]]

_NAMES_Q = "MATCH (n) WHERE n.uid IN $ids RETURN n.uid AS uid, n.name AS name, n.aliases AS aliases"
_MAX_IDS = 500

_ID_ALT = "|".join(p.pattern for p in ID_PATTERNS.values())
# Every ID pattern already carries its own alnum look-behind/ahead; a single case-insensitive group.
_ID = rf"(?i:{_ID_ALT})"
_WORD = r"[A-Z0-9][\w.\-/+]*"
_CONN = r"(?:of|for|and|or|the|in|to|on|a|an|with|via)"
_NAME_ID_RE = re.compile(
    rf"(?P<name>{_WORD}(?:\s+(?:{_CONN}\s+)*{_WORD}){{0,5}})\s*\(\s*(?P<bt>`?)(?P<id>{_ID})(?P=bt)\s*\)"
)
_ID_NAME_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<bt>`?)(?P<id>{_ID})(?P=bt)(?P<gap>\s*)\((?P<name>[A-Z0-9][^()\[\]\n]{{0,59}})\)"
)
_ANY_ID_RE = re.compile(_ID)
_SEP_RE = re.compile(r"\s*(?:,|/|&|\band\b|\bor\b)\s*", re.IGNORECASE)
_LEAD_FILLER = {
    "the", "a", "an", "actor", "group", "threat", "malware", "tool", "technique", "software",
    "campaign", "mitigation", "vulnerability", "tactic", "attacker", "apt",
}  # fmt: skip


def fetch_names(db: GraphDB, ids: Iterable[str]) -> NameMap:
    """One batched read: ``uid -> (name, aliases)`` for the canonical IDs in ``ids``
    (others are dropped before the query). Nodes with no usable name are omitted."""
    wanted = sorted({u for u in ids if id_kind(u) is not None})[:_MAX_IDS]
    if not wanted:
        return {}
    out: NameMap = {}
    for r in db.run_read(_NAMES_Q, ids=wanted):
        name = r.get("name")
        if isinstance(name, str) and name.strip() and name != r["uid"]:
            aliases = {a for a in (r.get("aliases") or []) if isinstance(a, str)}
            out[r["uid"]] = (name, aliases)
    return out


def _accepted(uid: str, names: NameMap) -> set[str]:
    name, aliases = names[uid]
    return {n for n in (normalize_name(x) for x in (name, *aliases)) if n}


def _ok_unit(unit: str, ok: set[str]) -> bool:
    words = unit.split()
    return any(normalize_name(" ".join(words[i:])) in ok for i in range(len(words)))


def _ok_parenthetical(content: str, ok: set[str]) -> bool:
    if normalize_name(content) in ok:
        return True
    return any(normalize_name(p) in ok for p in _SEP_RE.split(content) if p.strip())


def normalize_id_names(text: str, names: NameMap) -> tuple[str, list[str]]:
    """Fix names written next to a known canonical ID (``Name (ID)``, ``ID (Name)``,
    backticked IDs too). A name is kept when it equals the node name or an alias
    (case-insensitive, after ``normalize_name``); otherwise it becomes the canonical name.
    IDs missing from ``names`` are never touched. Returns ``(text, corrections)``."""
    if not names:
        return text, []
    fixes: list[str] = []

    def id_name(m: re.Match[str]) -> str:
        uid = m.group("id").upper()
        content = m.group("name").strip()
        if uid not in names or _ANY_ID_RE.search(content):
            return m.group(0)
        if _ok_parenthetical(content, _accepted(uid, names)):
            return m.group(0)
        canon = names[uid][0]
        fixes.append(f"{uid}: {content!r} -> {canon!r}")
        bt = m.group("bt")
        return f"{bt}{m.group('id')}{bt}{m.group('gap')}({canon})"

    def name_id(m: re.Match[str]) -> str:
        uid = m.group("id").upper()
        if uid not in names:
            return m.group(0)
        words = m.group("name").split()
        for i in range(len(words) - 1, -1, -1):  # only the words after any other ID
            if _ANY_ID_RE.fullmatch(words[i]):
                words = words[i + 1 :]
                break
        cand = " ".join(words)
        if not cand:
            return m.group(0)
        seps = list(_SEP_RE.finditer(cand))
        if seps:
            cand = cand[seps[-1].end() :]
        if not cand or _ok_unit(cand, _accepted(uid, names)):
            return m.group(0)
        keep = []
        cw = cand.split()
        while len(cw) > 1 and cw[0].lower() in _LEAD_FILLER:
            keep.append(cw.pop(0))
        canon = names[uid][0]
        fixes.append(f"{uid}: {' '.join(cw)!r} -> {canon!r}")
        name_text = m.group("name")
        start = name_text.rfind(" ".join(cw))
        return f"{name_text[:start]}{canon}{m.group(0)[len(name_text) :]}"

    text = _ID_NAME_RE.sub(id_name, text)
    text = _NAME_ID_RE.sub(name_id, text)
    return text, fixes


def annotate_row_ids(text: str, names: NameMap) -> str:
    """Append ``(Name)`` to bare canonical IDs in a Text2Cypher row line. IDs already
    parenthesised, followed by a name, or whose name already appears in the line stay."""
    if not names:
        return text
    low = text.casefold()
    out: list[str] = []
    last = 0
    for m in _ANY_ID_RE.finditer(text):
        uid = m.group(0).upper()
        if uid not in names:
            continue
        before, after = text[: m.start()], text[m.end() :]
        if before.endswith(("(", "(`")) or re.match(r"\s*\(|, name=", after):
            continue
        name = names[uid][0]
        if name.casefold() in low:
            continue
        out.append(text[last : m.end()])
        out.append(f" ({name})")
        last = m.end()
    out.append(text[last:])
    return "".join(out)
