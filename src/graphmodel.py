from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class NodeRow:
    label: str
    uid: str
    props: dict = field(default_factory=dict)


@dataclass(frozen=True)
class EdgeRow:
    type: str
    src: tuple[str, str]
    dst: tuple[str, str]
    source: str
    props: dict = field(default_factory=dict)
    confidence: float = 1.0
    evidence: tuple[str, ...] = ()


@dataclass
class GraphBatch:
    nodes: list[NodeRow] = field(default_factory=list)
    edges: list[EdgeRow] = field(default_factory=list)

    def extend(self, other: GraphBatch) -> GraphBatch:
        self.nodes.extend(other.nodes)
        self.edges.extend(other.edges)
        return self

    def counts(self) -> dict[str, int]:
        c: Counter[str] = Counter(n.label for n in self.nodes)
        c.update(e.type for e in self.edges)
        return dict(c)


def slug(s: str) -> str:
    ascii_s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_s.lower()).strip("-")


SECTORS: dict[str, str] = {
    "chemical": "Chemical",
    "commercial-facilities": "Commercial Facilities",
    "communications": "Communications",
    "critical-manufacturing": "Critical Manufacturing",
    "dams": "Dams",
    "defense-industrial-base": "Defense Industrial Base",
    "emergency-services": "Emergency Services",
    "energy": "Energy",
    "financial-services": "Financial Services",
    "food-agriculture": "Food and Agriculture",
    "government-facilities": "Government Facilities",
    "healthcare-public-health": "Healthcare and Public Health",
    "information-technology": "Information Technology",
    "nuclear": "Nuclear Reactors, Materials, and Waste",
    "transportation-systems": "Transportation Systems",
    "water": "Water and Wastewater Systems",
    "education": "Education",
    "other": "Other",
}
