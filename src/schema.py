from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.db import GraphDB

LABELS = frozenset(
    {
        "Tactic",
        "Technique",
        "ThreatActor",
        "Software",
        "Campaign",
        "Mitigation",
        "DetectionStrategy",
        "Analytic",
        "DataComponent",
        "Vulnerability",
        "Weakness",
        "AttackPattern",
        "Product",
        "Vendor",
        "Sector",
        "Country",
        "Asset",
        "Document",
        "Chunk",
        "Community",
    }
)
REL_TYPES = frozenset(
    {
        "SUBTECHNIQUE_OF",
        "IN_TACTIC",
        "USES",
        "ATTRIBUTED_TO",
        "MITIGATES",
        "DETECTS",
        "HAS_ANALYTIC",
        "USES_DATA",
        "EXPLOITS",
        "AFFECTS",
        "MADE_BY",
        "HAS_WEAKNESS",
        "CHILD_OF",
        "EXPLOITED_BY_PATTERN",
        "MAPS_TO",
        "ENABLES",
        "TARGETS",
        "ORIGINATES_FROM",
        "RUNS",
        "HAS_CHUNK",
        "NEXT_CHUNK",
        "MENTIONS",
        "DESCRIBES",
        "IN_COMMUNITY",
        "PARENT_OF",
    }
)

ENTITY_LABELS = (
    "ThreatActor", "Software", "Technique", "Campaign", "Product", "Mitigation", "Vulnerability"
)  # fmt: skip
VECTOR_LABELS = (
    "Technique",
    "ThreatActor",
    "Software",
    "Vulnerability",
    "Chunk",
    "Community",
)


def apply_schema(db: GraphDB, embed_dim: int) -> None:
    dim = int(embed_dim)
    for label in sorted(LABELS):
        db.run(
            f"CREATE CONSTRAINT {label.lower()}_uid IF NOT EXISTS "
            f"FOR (n:`{label}`) REQUIRE n.uid IS UNIQUE"
        )
    labels = "|".join(f"`{x}`" for x in ENTITY_LABELS)
    db.run(
        f"CREATE FULLTEXT INDEX entity_names IF NOT EXISTS FOR (n:{labels}) "
        "ON EACH [n.name, n.aliases_text, n.uid]"
    )
    db.run(
        "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (n:`Chunk`) ON EACH [n.text]"
    )
    for label in VECTOR_LABELS:
        db.run(
            f"CREATE VECTOR INDEX {label.lower()}_emb IF NOT EXISTS FOR (n:`{label}`) "
            f"ON (n.embedding) OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, "
            "`vector.similarity_function`: 'cosine'}}"
        )
