"""Gold-set types and builders: ``QAItem`` JSONL, handwritten questions, alias hold-out and
the CISA advisory technique gold."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from src.config import Settings
from src.db import GraphDB
from src.retrieve.query_analysis import QType

_FIELDS = (
    "id",
    "question",
    "qtype",
    "gold_answers",
    "gold_support",
    "org_specific",
    "post_cutoff",
    "template",
)


@dataclass
class QAItem:
    id: str
    question: str
    qtype: str
    gold_answers: set[str]
    gold_support: set[str]
    org_specific: bool
    post_cutoff: bool
    template: str

    def to_json(self) -> str:
        """One JSONL line. Sets become sorted lists so output is byte-stable."""
        d = {f: getattr(self, f) for f in _FIELDS}
        d["gold_answers"] = sorted(self.gold_answers)
        d["gold_support"] = sorted(self.gold_support)
        return json.dumps(d, sort_keys=True, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> QAItem:
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON: {e}") from e
        if not isinstance(d, dict):
            raise ValueError("expected a JSON object")  # noqa: TRY004
        missing = [f for f in _FIELDS if f not in d]
        if missing:
            raise ValueError(f"missing field(s): {', '.join(missing)}")
        if d["qtype"] not in {q.value for q in QType}:
            raise ValueError(f"unknown qtype {d['qtype']!r}")
        for f in ("gold_answers", "gold_support"):
            if not isinstance(d[f], list):
                raise ValueError(f"{f} must be a list")  # noqa: TRY004
        return cls(
            id=str(d["id"]),
            question=str(d["question"]),
            qtype=d["qtype"],
            gold_answers=set(d["gold_answers"]),
            gold_support=set(d["gold_support"]),
            org_specific=bool(d["org_specific"]),
            post_cutoff=bool(d["post_cutoff"]),
            template=str(d["template"]),
        )


def load_handwritten(path: Path) -> list[QAItem]:
    """Load ``eval/handwritten.jsonl``. A missing file gives ``[]``; a bad line raises
    ``ValueError`` naming its 1-based line number."""
    path = Path(path)
    if not path.exists():
        return []
    items: list[QAItem] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(QAItem.from_json(line))
        except ValueError as e:
            raise ValueError(f"{path}: line {n}: {e}") from e
    return items


def alias_holdout(db: GraphDB, frac: float = 0.2, seed: int = 7) -> list[tuple[str, str]]:
    """Deterministic ``(alias, uid)`` pairs sampled from ThreatActor aliases that differ from
    the actor name. ``frac`` of the eligible pairs, at least 1 when any exist."""
    rows = db.run(
        "MATCH (a:ThreatActor) UNWIND coalesce(a.aliases, []) AS al "
        "WITH DISTINCT al, a WHERE al <> a.name RETURN al AS alias, a.uid AS uid"
    )
    pairs = sorted({(r["alias"], r["uid"]) for r in rows})
    if not pairs:
        return []
    k = min(len(pairs), max(1, round(frac * len(pairs))))
    return sorted(random.Random(seed).sample(pairs, k))


def technique_gold(settings: Settings) -> dict[str, set[str]]:
    """``{advisory doc id: technique IDs}`` from ``gold_techniques.json``."""
    path = settings.data_dir / "processed" / "gold_techniques.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: build the advisory corpus first (src.corpus.cisa gold writer)"
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {doc: set(ids) for doc, ids in raw.items()}
