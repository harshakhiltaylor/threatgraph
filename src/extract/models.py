from typing import Literal

from pydantic import BaseModel

EntityType = Literal[
    "ThreatActor",
    "Malware",
    "Tool",
    "Campaign",
    "Vulnerability",
    "Product",
    "Sector",
    "Country",
]
RelationType = Literal[
    "USES", "EXPLOITS", "TARGETS", "ATTRIBUTED_TO", "ORIGINATES_FROM"
]


class ExtractedEntity(BaseModel):
    name: str
    type: EntityType
    description: str


class ExtractedRelation(BaseModel):
    source: str
    type: RelationType
    target: str
    evidence: str
    confidence: Literal["high", "medium", "low"]


class ExtractedBehavior(BaseModel):
    actor_or_software: str
    behavior: str
    evidence: str


class ChunkExtraction(BaseModel):
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]
    behaviors: list[ExtractedBehavior]
