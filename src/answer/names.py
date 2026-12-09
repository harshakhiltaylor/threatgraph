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
_BY_NAME_Q = (
    "MATCH (n) WHERE toLower(n.name) IN $names "
    "OR any(a IN coalesce(n.aliases, []) WHERE toLower(a) IN $names) "
    "RETURN n.uid AS uid, n.name AS name, n.aliases AS aliases LIMIT 500"
)

_ID_ALT = "|".join(p.pattern for p in ID_PATTERNS.values())
# Every ID pattern already carries its own alnum look-behind/ahead; a single case-insensitive group.
_ID = rf"(?i:{_ID_ALT})"
_EMPH = r"(?:\*\*|__|\*|_|)"  # markdown emphasis around an ID ("" = none)
_WORD = r"[A-Z0-9][\w.\-/+]*"
_CONN = r"(?:of|for|and|or|the|in|to|on|a|an|with|via)"
_NAME_ID_RE = re.compile(
    rf"(?P<name>{_WORD}(?:\s+(?:{_CONN}\s+)*{_WORD}){{0,5}})\s*\(\s*(?P<w>{_EMPH})(?P<bt>`?)(?P<id>{_ID})(?P=bt)(?P=w)\s*\)"
)
_ID_NAME_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?P<w>{_EMPH})(?P<bt>`?)(?P<id>{_ID})(?P=bt)(?P=w)(?P<gap>\s*)\((?P<name>[A-Z0-9][^()\[\]\n]{{0,59}})\)"
)
_ANY_ID_RE = re.compile(_ID)
_SEP_RE = re.compile(r"\s*(?:,|/|&|\band\b|\bor\b)\s*", re.IGNORECASE)


def fetch_names(db: GraphDB, ids: Iterable[str]) -> NameMap:
    """One batched read: ``uid -> (name, aliases)`` for the canonical IDs in ``ids``
    (others are dropped before the query). Nodes with no usable name are omitted."""
    wanted = sorted({u for u in ids if id_kind(u) is not None})
    if len(wanted) > _MAX_IDS:
        log.warning("name lookup truncated: %d IDs, keeping %d", len(wanted), _MAX_IDS)
        wanted = wanted[:_MAX_IDS]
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


def _index(names: NameMap) -> dict[str, set[str]]:
    """normalised name or alias -> the uids that carry it."""
    idx: dict[str, set[str]] = {}
    for uid in names:
        for n in _accepted(uid, names):
            idx.setdefault(n, set()).add(uid)
    return idx


def _other_entity(norm: str, uid: str, idx: dict[str, set[str]]) -> str | None:
    """The one different, same-kind uid that owns ``norm``; None when it is no entity name,
    belongs to ``uid`` too, is ambiguous (several uids) or is another kind of entity (a
    tactic called "Impact" is not a technique confusion)."""
    uids = idx.get(norm)
    if not uids or uid in uids or len(uids) > 1:
        return None
    (other,) = uids
    return other if id_kind(other) == id_kind(uid) else None


def _lead(content: str) -> str:
    return re.split(r"[/,]", content, maxsplit=1)[0].strip()


def _name_candidate(name_text: str) -> list[str]:
    """Words of the name written before ``(ID)``: after any other ID and after the last
    separator ("A and B (ID)" -> B)."""
    words = name_text.split()
    for i in range(len(words) - 1, -1, -1):
        if _ANY_ID_RE.fullmatch(words[i]):
            words = words[i + 1 :]
            break
    cand = " ".join(words)
    seps = list(_SEP_RE.finditer(cand))
    return (cand[seps[-1].end() :] if seps else cand).split()


_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_LINK_RE = re.compile(r"\[[^\]\n]*\]\([^)\n]*\)")
_CODE_RE = re.compile(r"`[^`\n]+`")


def _segments(text: str) -> list[tuple[str, bool]]:
    """Split into ``(chunk, protected)``: code fences, markdown links and inline code
    spans are protected, except a code span that is just one canonical ID."""
    spans: list[tuple[int, int]] = []
    for rx in (_FENCE_RE, _LINK_RE, _CODE_RE):
        for m in rx.finditer(text):
            if rx is _CODE_RE and id_kind(m.group(0).strip("`")) is not None:
                continue
            if not any(a < m.end() and m.start() < b for a, b in spans):
                spans.append((m.start(), m.end()))
    spans.sort()
    out, pos = [], 0
    for a, b in spans:
        out += [(text[pos:a], False), (text[a:b], True)]
        pos = b
    out.append((text[pos:], False))
    return [(t, p) for t, p in out if t]


def candidate_names(text: str, limit: int = 100) -> list[str]:
    """Lower-cased name strings written next to IDs in ``text`` (leading parenthetical
    segments and the word suffixes before ``(ID)``), for one batched lookup."""
    out: dict[str, None] = {}
    for chunk, protected in _segments(text):
        if protected:
            continue
        for m in _ID_NAME_RE.finditer(chunk):
            out[_lead(m.group("name")).lower()] = None
        for m in _NAME_ID_RE.finditer(chunk):
            w = _name_candidate(m.group("name"))
            for i in range(len(w)):
                out[" ".join(w[i:]).lower()] = None
    return [c for c in out if c][:limit]


def fetch_by_names(db: GraphDB, candidates: Iterable[str]) -> NameMap:
    """One bounded read: entities whose name or alias (lower-cased) is in ``candidates``.
    A name-or-alias scan over ~15k nodes, read-only with the default timeout."""
    wanted = sorted({c for c in candidates if c})[:100]
    if not wanted:
        return {}
    out: NameMap = {}
    for r in db.run_read(_BY_NAME_Q, names=wanted):
        name = r.get("name")
        if r.get("uid") and isinstance(name, str) and name.strip():
            out[r["uid"]] = (
                name,
                {a for a in (r.get("aliases") or []) if isinstance(a, str)},
            )
    return out


def normalize_id_names(text: str, names: NameMap) -> tuple[str, list[str]]:
    """Rewrite only cross-entity name confusions next to a canonical ID.

    ``ID (Name)``: the leading ``/``- or ``,``-separated segment is replaced (with the
    whole parenthetical) by the ID's canonical name when it is the name or alias of one
    different entity of the same kind. ``Name (ID)`` likewise rewrites the matching word
    suffix. Glosses (CVSS, counts, countries, abbreviations) and ambiguous names are left
    alone, as are code fences, inline code (except a lone backticked ID) and link labels.
    ``names`` must also hold the other entities worth recognising. Returns
    ``(text, corrections)``."""
    if not names:
        return text, []
    idx = _index(names)
    fixes: list[str] = []

    def id_name(m: re.Match[str]) -> str:
        uid = m.group("id").upper()
        content = m.group("name").strip()
        if uid not in names or _ANY_ID_RE.search(content):
            return m.group(0)
        lead = _lead(content)
        norm = normalize_name(lead)
        if not norm or norm in _accepted(uid, names):
            return m.group(0)
        other = _other_entity(norm, uid, idx)
        if other is None:
            return m.group(0)
        canon = names[uid][0]
        fixes.append(f"{uid}: {lead!r} (is {other}) -> {canon!r}")
        w, bt = m.group("w"), m.group("bt")
        return f"{w}{bt}{m.group('id')}{bt}{w}{m.group('gap')}({canon})"

    def name_id(m: re.Match[str]) -> str:
        uid = m.group("id").upper()
        if uid not in names:
            return m.group(0)
        words = _name_candidate(m.group("name"))
        ok = _accepted(uid, names)
        norms = [normalize_name(" ".join(words[i:])) for i in range(len(words))]
        if any(n in ok for n in norms):
            return m.group(0)
        for i, n in enumerate(norms):
            other = _other_entity(n, uid, idx)
            if other is None:
                continue
            suffix = " ".join(words[i:])
            name_text = m.group("name")
            start = name_text.rfind(suffix)
            canon = names[uid][0]
            fixes.append(f"{uid}: {suffix!r} (is {other}) -> {canon!r}")
            return f"{name_text[:start]}{canon}{m.group(0)[len(name_text) :]}"
        return m.group(0)

    parts = []
    for chunk, protected in _segments(text):
        if not protected:
            chunk = _NAME_ID_RE.sub(name_id, _ID_NAME_RE.sub(id_name, chunk))
        parts.append(chunk)
    return "".join(parts), fixes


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
