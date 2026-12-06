"""Set-based precision / recall / F1, ranking metrics and abstention scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.ids import all_ids


@dataclass(frozen=True)
class PRF:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def prf_from_counts(tp: int, fp: int, fn: int) -> PRF:
    """Zero denominators score 0.0, except an empty prediction against empty gold (1.0)."""
    if tp + fp + fn == 0:
        return PRF(1.0, 1.0, 1.0, 0, 0, 0)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return PRF(p, r, f1, tp, fp, fn)


def set_prf(pred: set, gold: set) -> PRF:
    tp = len(pred & gold)
    return prf_from_counts(tp, len(pred - gold), len(gold - pred))


def answer_ids(text: str, known_hostnames: set[str]) -> set[str]:
    """Every ID in ``text`` (``all_ids``) plus each known hostname that appears as a whole
    token, case-insensitively, in its canonical spelling. ``fw-01`` does not match inside
    ``fw-010``, ``fw-01x`` or ``fw-01.corp.local`` (a trailing ``.`` before a word character
    continues the name; a sentence-final ``fw-01.`` still matches)."""
    found = all_ids(text)
    canon = {h.lower(): h for h in known_hostnames if h}
    if canon:
        alt = "|".join(re.escape(h) for h in sorted(canon, key=len, reverse=True))
        pat = re.compile(rf"(?<![\w-])({alt})(?![\w-]|\.\w)", re.IGNORECASE)
        found |= {canon[m.group(1).lower()] for m in pat.finditer(text)}
    return found


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    """Fraction of ``gold`` found in the first ``k`` retrieved IDs. Empty gold or ``k <= 0``
    scores 0.0 (callers skip items without gold support)."""
    if not gold or k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & gold) / len(gold)


def mrr(retrieved: list[str], gold: set[str]) -> float:
    """Reciprocal rank of the first retrieved ID in ``gold``; 0.0 if none (or gold empty)."""
    for rank, uid in enumerate(retrieved, start=1):
        if uid in gold:
            return 1 / rank
    return 0.0


def is_unanswerable(item) -> bool:
    return item.qtype == "OUT_OF_SCOPE" or item.template == "unanswerable"


def abstention_correct(item, answer) -> bool:
    """Unanswerable item: correct iff the answer abstained. Answerable item: correct iff it
    did not abstain. ``answer`` is anything with an ``abstained`` flag."""
    return bool(answer.abstained) == is_unanswerable(item)
