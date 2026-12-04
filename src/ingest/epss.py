from __future__ import annotations

import json
from pathlib import Path

from src.graphmodel import GraphBatch, NodeRow


def parse_epss(path: Path) -> GraphBatch:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    batch = GraphBatch()
    rows = data.get("data", []) if isinstance(data, dict) else []
    for row in rows:
        if not isinstance(row, dict) or not row.get("cve"):
            continue
        try:
            props = {
                "epss": float(row["epss"]),
                "epss_percentile": float(row["percentile"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
        if row.get("date"):
            props["epss_date"] = str(row["date"])
        batch.nodes.append(NodeRow("Vulnerability", row["cve"], props))
    return batch
