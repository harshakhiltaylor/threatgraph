"""Graph facts: one readable line per relationship, plus shared Cypher helpers."""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable
from dataclasses import dataclass, field

from src.schema import LABELS

# Lexical (Document, Chunk) and Community nodes are not entities: retrievers never expand
# through them and they do not count towards an entity's degree (as in graph.features).
NON_ENTITY = ("Document", "Chunk", "Community")
ENTITY_LABELS = tuple(sorted(LABELS - set(NON_ENTITY)))


def match_uids(var: str, uids_expr: str, labels: Iterable[str] = ENTITY_LABELS) -> str:
    """Cypher clause binding ``var`` to the nodes whose ``uid`` is in ``uids_expr`` (e.g.
    ``$seeds`` or ``[$a]``) and that carry one of ``labels``.

    Uid constraints are per label, so an unlabelled ``(n) WHERE n.uid IN ...`` scans every
    node. This is one ``UNION`` branch per label instead, each a unique-index seek (UNION
    also dedupes a node carrying two labels). ``var``, ``uids_expr`` and ``labels`` are
    caller constants; labels are re-checked against the schema whitelist."""
    labels = sorted(set(labels))
    bad = [x for x in labels if x not in LABELS]
    if bad or not labels:
        raise ValueError(f"invalid labels: {bad or labels!r}")
    branches = "\n  UNION\n  ".join(
        f"MATCH ({var}:`{x}`) WHERE {var}.uid IN {uids_expr} RETURN {var}"
        for x in labels
    )
    return f"CALL () {{\n  {branches}\n}}"


def non_entity(var: str) -> str:
    """Cypher predicate: ``var`` is a lexical or community node. ``var`` is a constant
    identifier chosen by the caller, never user input."""
    return "(" + " OR ".join(f"{var}:`{x}`" for x in NON_ENTITY) + ")"


def degree_expr(var: str) -> str:
    """Cypher expression: the stored ``degree`` of ``var``, else its live entity degree."""
    return (
        f"coalesce({var}.degree, COUNT {{ ({var})--(z) WHERE NOT {non_entity('z')} }})"
    )


def edge_projection(rel: str) -> str:
    """Cypher map projecting relationship ``rel`` into the row ``edge_fact`` reads."""
    return (
        f"{{src: startNode({rel}).uid, src_name: startNode({rel}).name, type: type({rel}), "
        f"dst: endNode({rel}).uid, dst_name: endNode({rel}).name, "
        f"sources: coalesce({rel}.sources, []), "
        f"authoritative: coalesce({rel}.authoritative, false), "
        f"confidence: coalesce({rel}.confidence, 1.0), "
        f"support_count: coalesce({rel}.support_count, 1), "
        f"evidence: coalesce({rel}.evidence, [])}}"
    )


@dataclass(frozen=True)
class Fact:
    text: str
    uids: tuple[str, ...]
    source: str
    authoritative: bool
    score: float


@dataclass
class GraphContext:
    facts: list[Fact] = field(default_factory=list)
    chunk_uids: list[str] = field(default_factory=list)
    community_uids: list[str] = field(default_factory=list)


def node_text(uid: str, name: object) -> str:
    """``"Name (uid)"``, or the bare uid when the node has no name."""
    return f"{name} ({uid})" if name else uid


def edge_score(confidence: float, support_count: int, degree: int | None) -> float:
    """``confidence * support_count / log(2 + degree)``: well-supported edges to
    specific (low-degree) nodes rank first."""
    return (
        float(confidence)
        * float(support_count)
        / math.log(2 + max(int(degree or 0), 0))
    )


def edge_key(row: dict) -> tuple[str, str, str]:
    return (row["src"], row["type"], row["dst"])


def edge_fact(row: dict, degree: int | None = None) -> Fact:
    """A ``Fact`` from an ``edge_projection`` row. ``degree`` is that of the node being
    reached (the far end of the hop); without it the score uses degree 0."""
    sources = ",".join(row["sources"])
    text = (
        f"{node_text(row['src'], row['src_name'])} {row['type']} "
        f"{node_text(row['dst'], row['dst_name'])} [{sources}]"
    )
    return Fact(
        text=text,
        uids=(row["src"], row["dst"]),
        source=sources,
        authoritative=bool(row["authoritative"]),
        score=edge_score(row["confidence"], row["support_count"], degree),
    )


def clamp_int(value: object, lo: int, hi: int) -> int:
    """``value`` as an int clamped to ``[lo, hi]``. Non-integers (str, float, None) raise
    ``TypeError``, so nothing but an int ever reaches an interpolated Cypher pattern."""
    if isinstance(value, bool):
        raise TypeError(f"expected an int, got {value!r}")
    return max(lo, min(hi, operator.index(value)))
