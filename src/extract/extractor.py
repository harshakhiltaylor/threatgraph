import re

from src.config import Settings
from src.corpus.chunk import Chunk
from src.extract.models import ChunkExtraction
from src.extract.prompts import EXTRACT_SYSTEM, GLEAN_USER_TEMPLATE, build_user_prompt
from src.ingest.aliases import normalize_name
from src.llm import LLM, LLMFailure, LLMItem

MAX_EVIDENCE_CHARS = 300


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).casefold().strip()


def merge_extractions(a: ChunkExtraction, b: ChunkExtraction) -> ChunkExtraction:
    """Union of two extractions; on a key collision the item from ``a`` wins."""
    ents, rels, behs = {}, {}, {}
    for e in [*a.entities, *b.entities]:
        ents.setdefault((normalize_name(e.name), e.type), e)
    for r in [*a.relations, *b.relations]:
        rels.setdefault((normalize_name(r.source), r.type, normalize_name(r.target)), r)
    for x in [*a.behaviors, *b.behaviors]:
        behs.setdefault((normalize_name(x.actor_or_software), x.behavior[:80].casefold()), x)
    return ChunkExtraction(
        entities=list(ents.values()), relations=list(rels.values()), behaviors=list(behs.values())
    )


def filter_ungrounded(ex: ChunkExtraction, chunk_text: str) -> ChunkExtraction:
    """Drop relations/behaviours whose evidence is not a verbatim (whitespace/case-insensitive)
    span of the chunk or exceeds 300 chars, and relations whose endpoints are not entities."""
    text = _norm_text(chunk_text)
    names = {normalize_name(e.name) for e in ex.entities}

    def grounded(evidence: str) -> bool:
        if len(evidence) > MAX_EVIDENCE_CHARS:
            return False
        n = _norm_text(evidence)
        return bool(n) and n in text

    return ChunkExtraction(
        entities=ex.entities,
        relations=[
            r
            for r in ex.relations
            if grounded(r.evidence)
            and normalize_name(r.source) in names
            and normalize_name(r.target) in names
        ],
        behaviors=[b for b in ex.behaviors if grounded(b.evidence)],
    )


def extract_chunks(
    llm: LLM,
    chunks: list[tuple[Chunk, str]],
    settings: Settings,
    *,
    gleaning_passes: int | None = None,
) -> dict[str, ChunkExtraction | LLMFailure]:
    passes = settings.gleaning_passes if gleaning_passes is None else gleaning_passes
    by_uid = {c.uid: (c, title) for c, title in chunks}
    prompts = {uid: build_user_prompt(c, title) for uid, (c, title) in by_uid.items()}

    pass1 = llm.map_structured(
        [LLMItem(uid, EXTRACT_SYSTEM, p) for uid, p in prompts.items()],
        schema=ChunkExtraction,
        role="extract",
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
        glean = llm.map_structured(items, schema=ChunkExtraction, role="extract")
        for uid in live:
            g = glean.get(uid)
            if isinstance(g, ChunkExtraction):
                results[uid] = merge_extractions(results[uid], g)

    return {
        uid: filter_ungrounded(r, by_uid[uid][0].text) if isinstance(r, ChunkExtraction) else r
        for uid, r in results.items()
    }
