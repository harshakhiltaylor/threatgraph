import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, fields

from src.config import Settings
from src.corpus.chunk import Chunk
from src.extract.models import ChunkExtraction, ExtractedEntity
from src.extract.prompts import EXTRACT_SYSTEM, GLEAN_USER_TEMPLATE, build_user_prompt
from src.ingest.aliases import normalize_name
from src.llm import LLM, LLMFailure, LLMItem

log = logging.getLogger(__name__)

MAX_EVIDENCE_CHARS = 300

# Generic references that must never become an endpoint or a ThreatActor entity.
GENERIC_ACTOR_TERMS = frozenset(
    {
        "actor",
        "actors",
        "cyber actors",
        "threat actors",
        "threat actor",
        "malicious actors",
        "apt actors",
        "the actors",
        "the group",
        "group",
        "the actor",
        "hackers",
        "the hackers",
        "adversaries",
        "the adversaries",
        "attackers",
        "the attackers",
        "the threat actors",
        "malicious cyber actors",
        "they",
        "the malware",
        "the attacker",
        "the adversary",
    }
)
_GENERIC_LAST_WORDS = frozenset(
    {"actor", "actors", "hackers", "adversaries", "attackers"}
)

# Defender / author organisations and roles that must never become a ThreatActor or Campaign.
# Matched as whole-word sequences of the lowercased alphanumeric words of a name, so
# "the CISA red team", "NCSC-NZ" and "MS-ISAC" all match. Applied after the LLM cache.
DEFENDER_TERMS: tuple[tuple[str, ...], ...] = tuple(
    tuple(t.split())
    for t in (
        "cisa", "fbi", "nsa", "ms isac", "ei isac", "ncsc", "asd", "acsc", "cccs", "cse", "bsi",
        "anssi", "nisc", "jpcert", "kisa", "nis", "cert cc",
        "cybersecurity and infrastructure security agency", "federal bureau of investigation",
        "national security agency",
        "red team", "blue team", "authoring agencies", "partner agencies", "u s government",
        "federal agencies", "authoring organizations",
    )
)  # fmt: skip
_DEFENDER_TYPES = frozenset({"ThreatActor", "Campaign"})

# relation type -> entity type its target must have (only these may be repaired)
_REPAIRABLE_TARGET = {
    "EXPLOITS": "Vulnerability",
    "ATTRIBUTED_TO": "ThreatActor",
    "ORIGINATES_FROM": "Country",
}

_UNICODE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2026": "...",
    }
)


@dataclass
class ExtractionStats:
    # extractor filter (per chunk)
    dropped_ungrounded: int = 0
    dropped_long: int = 0
    dropped_endpoint: int = 0
    dropped_generic: int = 0
    repaired_endpoint: int = 0
    glean_failed: int = 0
    dropped_defender: int = 0
    # writer (per relation / behaviour / entity)
    invalid_pairs: int = 0
    dropped_unresolved: int = 0
    dropped_generic_behavior: int = 0
    skipped_technique_named_tool: int = 0
    # pipeline
    docs: int = 0
    chunks_total: int = 0
    chunks_ok: int = 0
    failed: int = 0
    failed_reasons: Counter[str] = field(default_factory=Counter)
    skipped_boilerplate: int = 0
    behaviors: int = 0
    link_calls: int = 0
    extract_seconds: float = 0.0
    link_seconds: float = 0.0
    seconds: float = 0.0

    def as_dict(self) -> dict:
        return {
            f.name: dict(v) if isinstance(v := getattr(self, f.name), Counter) else v
            for f in fields(self)
        }

    def summary(self) -> str:
        parts = []
        for k, v in self.as_dict().items():
            parts.append(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}")
        return " ".join(parts)


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(_UNICODE_MAP)
    return re.sub(r"\s+", " ", s).casefold().strip()


def is_generic_actor(name: str) -> bool:
    words = re.sub(r"[^a-z0-9]+", " ", name.casefold()).split()
    if not words:
        return False
    return " ".join(words) in GENERIC_ACTOR_TERMS or words[-1] in _GENERIC_LAST_WORDS


_SHORT_TERM_CHARS = (
    3  # "asd", "nis", "cse"...: too ambiguous to match inside a longer name
)


def is_defender(name: str) -> bool:
    """True if ``name`` names a defender/author organisation or role (``DEFENDER_TERMS``).

    Terms of up to 3 letters must be the whole name (a leading "the" ignored), so "ASD" and
    "the FBI" match but "ASD Group Alpha" does not; longer terms match as a word sequence
    anywhere in the name ("the CISA red team", "NCSC-NZ")."""
    words = re.sub(r"[^a-z0-9]+", " ", name.casefold()).split()
    if words[:1] == ["the"]:
        words = words[1:]
    for term in DEFENDER_TERMS:
        if len("".join(term)) <= _SHORT_TERM_CHARS:
            if tuple(words) == term:
                return True
            continue
        n = len(term)
        if any(tuple(words[i : i + n]) == term for i in range(len(words) - n + 1)):
            return True
    return False


def merge_extractions(a: ChunkExtraction, b: ChunkExtraction) -> ChunkExtraction:
    """Union of two extractions; on a key collision the item from ``a`` wins."""
    ents, rels, behs = {}, {}, {}
    for e in [*a.entities, *b.entities]:
        ents.setdefault((normalize_name(e.name), e.type), e)
    for r in [*a.relations, *b.relations]:
        rels.setdefault((normalize_name(r.source), r.type, normalize_name(r.target)), r)
    for x in [*a.behaviors, *b.behaviors]:
        behs.setdefault(
            (normalize_name(x.actor_or_software), x.behavior[:80].casefold()), x
        )
    return ChunkExtraction(
        entities=list(ents.values()),
        relations=list(rels.values()),
        behaviors=list(behs.values()),
    )


def filter_ungrounded(
    ex: ChunkExtraction, chunk_text: str, stats: ExtractionStats | None = None
) -> ChunkExtraction:
    """Drop relations/behaviours whose evidence is not a verbatim (whitespace/case/unicode
    insensitive) span of the chunk or exceeds 300 chars; drop relations whose endpoints are not
    entities or are generic actor phrases. A missing EXPLOITS/ATTRIBUTED_TO/ORIGINATES_FROM target
    that occurs in the chunk is repaired by adding a typed entity. Generic ThreatActor entities
    are removed. Defender/author organisations (``is_defender``) typed ThreatActor or Campaign
    are removed with their relations and behaviours; a behaviour actor that is not an entity
    is checked by name, and a defender is never repaired into a ThreatActor target."""
    st = stats if stats is not None else ExtractionStats()
    text = _norm_text(chunk_text)
    compact = normalize_name(chunk_text)
    entities = []
    defenders: set[str] = set()  # normalised names of dropped defender actors/campaigns
    typed: set[str] = set()  # normalised names of every other entity
    for e in ex.entities:
        if e.type in _DEFENDER_TYPES and is_defender(e.name):
            st.dropped_defender += 1
            defenders.add(normalize_name(e.name))
        else:
            typed.add(normalize_name(e.name))
            if not (e.type == "ThreatActor" and is_generic_actor(e.name)):
                entities.append(e)
    names = {n for n in (normalize_name(e.name) for e in entities) if n}

    def grounded(evidence: str) -> bool | None:
        """True ok; False ungrounded; None too long."""
        if len(evidence) > MAX_EVIDENCE_CHARS:
            st.dropped_long += 1
            return None
        n = _norm_text(evidence)
        if n and n in text:
            return True
        st.dropped_ungrounded += 1
        return False

    relations = []
    for r in ex.relations:
        if (
            normalize_name(r.source) in defenders
            or normalize_name(r.target) in defenders
        ):
            st.dropped_defender += 1
            continue
        if not grounded(r.evidence):
            continue
        if is_generic_actor(r.source) or is_generic_actor(r.target):
            st.dropped_generic += 1
            continue
        s_key, t_key = normalize_name(r.source), normalize_name(r.target)
        if s_key not in names or not s_key:
            st.dropped_endpoint += 1
            continue
        if t_key not in names or not t_key:
            etype = _REPAIRABLE_TARGET.get(r.type)
            if etype in _DEFENDER_TYPES and is_defender(r.target):
                st.dropped_defender += 1  # never repair a defender into a ThreatActor
                continue
            if etype and t_key and t_key in compact:
                entities.append(
                    ExtractedEntity(name=r.target, type=etype, description="")  # type: ignore[arg-type]
                )
                names.add(t_key)
                st.repaired_endpoint += 1
            else:
                st.dropped_endpoint += 1
                continue
        relations.append(r)

    behaviors = []
    for b in ex.behaviors:
        actor = normalize_name(b.actor_or_software)
        if actor in defenders or (
            actor not in typed and is_defender(b.actor_or_software)
        ):
            st.dropped_defender += 1
        else:
            behaviors.append(b)

    return ChunkExtraction(
        entities=entities,
        relations=relations,
        behaviors=[b for b in behaviors if grounded(b.evidence)],
    )


def extract_chunks(
    llm: LLM,
    chunks: list[tuple[Chunk, str]],
    settings: Settings,
    *,
    gleaning_passes: int | None = None,
    stats: ExtractionStats | None = None,
) -> dict[str, ChunkExtraction | LLMFailure]:
    st = stats if stats is not None else ExtractionStats()
    passes = settings.gleaning_passes if gleaning_passes is None else gleaning_passes
    by_uid = {c.uid: (c, title) for c, title in chunks}
    prompts = {uid: build_user_prompt(c, title) for uid, (c, title) in by_uid.items()}

    pass1 = llm.map_structured(
        [LLMItem(uid, EXTRACT_SYSTEM, p) for uid, p in prompts.items()],
        schema=ChunkExtraction,
        role="extract",
        max_tokens=settings.extract_max_tokens,
    )
    results: dict[str, ChunkExtraction | LLMFailure] = dict(pass1)

    for _ in range(passes):
        live = [uid for uid, r in results.items() if isinstance(r, ChunkExtraction)]
        if not live:
            break
        items = [
            LLMItem(
                uid,
                EXTRACT_SYSTEM,
                prompts[uid]
                + GLEAN_USER_TEMPLATE.format(previous=results[uid].model_dump_json()),
            )
            for uid in live
        ]
        glean = llm.map_structured(
            items,
            schema=ChunkExtraction,
            role="extract",
            max_tokens=settings.extract_max_tokens,
        )
        for uid in live:
            g = glean.get(uid)
            if isinstance(g, ChunkExtraction):
                results[uid] = merge_extractions(results[uid], g)
            else:
                st.glean_failed += 1

    out = {
        uid: filter_ungrounded(r, by_uid[uid][0].text, st)
        if isinstance(r, ChunkExtraction)
        else r
        for uid, r in results.items()
    }
    log.debug("extraction stats: %s", st.summary())
    return out
