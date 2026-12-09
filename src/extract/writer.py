"""Turn one chunk's filtered extraction into a ``GraphBatch`` of LLM-sourced rows.

Nodes: a ``new`` resolution whose uid is not yet in the graph creates the node
(``extracted=True``, ``name``, ``kind`` for Software, ``reported_descriptions``). Any other
resolution only appends its description to
``reported_descriptions`` (the loader unions that list), so authoritative props are never
touched. A ``fixed`` resolution (Sector/Country) emits a bare row; MERGE keeps it idempotent.

Edges (all ``source="llm"``, evidence = the chunk uid): ``MENTIONS`` chunk -> entity, the
schema-valid relations, and ``USES`` actor/software/campaign -> Technique for linked behaviours.
"""

from __future__ import annotations

from collections.abc import Callable

from src.corpus.chunk import Chunk
from src.extract.extractor import ExtractionStats, is_generic_actor
from src.extract.models import ChunkExtraction, ExtractedEntity
from src.extract.resolver import Resolution
from src.extract.technique_linker import LinkedBehavior
from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ingest.aliases import normalize_name

CONFIDENCE = {"high": 0.9, "medium": 0.7, "low": 0.5}
BEHAVIOR_CONFIDENCE = 0.7
MENTION_CONFIDENCE = CONFIDENCE["medium"]

_ACTORS = frozenset({"ThreatActor", "Campaign", "Software"})
# relation type -> (allowed source labels, allowed target labels)
VALID_PAIRS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "USES": (_ACTORS, frozenset({"Software"})),
    "EXPLOITS": (_ACTORS, frozenset({"Vulnerability"})),
    "TARGETS": (
        frozenset({"ThreatActor", "Campaign"}),
        frozenset({"Sector", "Country"}),
    ),
    "ATTRIBUTED_TO": (frozenset({"Campaign"}), frozenset({"ThreatActor"})),
    "ORIGINATES_FROM": (frozenset({"ThreatActor"}), frozenset({"Country"})),
}
# entity types tried, in order, for a behaviour actor that is not an entity of the chunk
_BEHAVIOR_TYPES = ("ThreatActor", "Tool", "Campaign")

Resolve = Callable[[str, str, str], Resolution | None]
Exists = Callable[[str, str], bool]


def _never(label: str, uid: str) -> bool:
    return False


def _node_row(e: ExtractedEntity, res: Resolution, is_new: bool) -> NodeRow | None:
    desc = e.description.strip()
    if res.method == "fixed":
        return NodeRow(res.label, res.uid, {})
    if is_new:
        props: dict = {"extracted": True, "name": e.name.strip()}
        if res.label == "Software":
            props["kind"] = "malware" if e.type == "Malware" else "tool"
        if desc:
            props["reported_descriptions"] = [desc]
        return NodeRow(res.label, res.uid, props)
    return (
        NodeRow(res.label, res.uid, {"reported_descriptions": [desc]}) if desc else None
    )


def _behavior_source(
    actor: str, by_name: dict[str, list[Resolution]], resolve: Resolve
) -> Resolution | None:
    """The chunk entity named ``actor``, else an existing actor/software/campaign node.
    A name that only resolves as ``new`` is not created from a behaviour."""
    for res in by_name.get(normalize_name(actor), ()):
        if res.label in _ACTORS:
            return res
    for typ in _BEHAVIOR_TYPES:
        res = resolve(actor, typ, "")
        if (
            res is not None
            and res.method not in ("new", "fixed")
            and res.label in _ACTORS
        ):
            return res
    return None


def extraction_batch(
    chunk: Chunk,
    ex: ChunkExtraction,
    resolve: Resolve,
    linked: list[LinkedBehavior],
    *,
    stats: ExtractionStats | None = None,
    technique_names: frozenset[str] = frozenset(),
    exists: Exists = _never,
) -> GraphBatch:
    """``technique_names``: normalised Technique names; a Malware/Tool that resolves ``new``
    under such a name (e.g. "PowerShell") is a technique, not software, and is skipped.

    ``exists(label, uid)``: True if the node is already in the graph. A ``new`` resolution
    whose uid already exists (a slug collision, or a node created earlier in the run) is
    treated as existing: only its description is appended, never ``extracted/name/kind``."""
    st = stats if stats is not None else ExtractionStats()
    b = GraphBatch()
    ev = (chunk.uid,)
    by_name: dict[str, list[Resolution]] = {}
    mentioned: set[tuple[str, str]] = set()

    for e in ex.entities:
        res = resolve(e.name, e.type, e.description)
        if res is None:
            continue
        key = normalize_name(e.name)
        is_new = res.method == "new" and not exists(res.label, res.uid)
        if is_new and res.label == "Software" and key in technique_names:
            st.skipped_technique_named_tool += 1
            continue
        row = _node_row(e, res, is_new)
        if row is not None:
            b.nodes.append(row)
        resolved = by_name.setdefault(key, [])
        if res not in resolved:
            resolved.append(res)
        if (res.label, res.uid) not in mentioned:
            mentioned.add((res.label, res.uid))
            b.edges.append(
                EdgeRow(
                    "MENTIONS",
                    ("Chunk", chunk.uid),
                    (res.label, res.uid),
                    "llm",
                    confidence=MENTION_CONFIDENCE,
                    evidence=ev,
                )
            )

    for r in ex.relations:
        srcs = by_name.get(normalize_name(r.source), [])
        dsts = by_name.get(normalize_name(r.target), [])
        if not srcs or not dsts:
            st.dropped_unresolved += 1
            continue
        ok_src, ok_dst = VALID_PAIRS[r.type]
        pair = next(
            (
                (s, d)
                for s in srcs
                for d in dsts
                if s.label in ok_src and d.label in ok_dst and s.uid != d.uid
            ),
            None,
        )
        if pair is None:
            st.invalid_pairs += 1
            continue
        s, d = pair
        b.edges.append(
            EdgeRow(
                r.type,
                (s.label, s.uid),
                (d.label, d.uid),
                "llm",
                {"evidence_text": r.evidence},
                CONFIDENCE[r.confidence],
                ev,
            )
        )

    for lb in linked:
        if not lb.technique_uids:
            continue
        actor = lb.behavior.actor_or_software
        src = (
            None
            if is_generic_actor(actor)
            else _behavior_source(actor, by_name, resolve)
        )
        if src is None:
            st.dropped_generic_behavior += 1
            continue
        props = {
            "evidence_text": lb.behavior.evidence,
            "behavior": lb.behavior.behavior,
        }
        for t in lb.technique_uids:
            b.edges.append(
                EdgeRow(
                    "USES",
                    (src.label, src.uid),
                    ("Technique", t),
                    "llm",
                    props,
                    BEHAVIOR_CONFIDENCE,
                    ev,
                )
            )
    return b
