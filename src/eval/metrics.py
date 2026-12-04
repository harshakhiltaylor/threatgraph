"""Set-based precision / recall / F1."""

from __future__ import annotations

from dataclasses import dataclass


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
