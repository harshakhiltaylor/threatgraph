"""CTID KEV -> ATT&CK mapping parser (Mappings Explorer export).

Real fields per entry of ``mapping_objects``: ``capability_id`` (CVE id),
``attack_object_id``, ``mapping_type``. Emits only ENABLES edges, no nodes: the
loader MATCHes both endpoints, and the ingest pipeline loads KEV and ATT&CK
nodes first, so unknown IDs drop instead of creating stubs. IDs revoked in the
current ATT&CK release are remapped through ``revoked``; they are never invented.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.graphmodel import EdgeRow, GraphBatch
from src.ids import id_kind
from src.ingest.cwe_capec import unmapped_ids  # noqa: F401  (re-exported)

MAPPING_TYPES = {"exploitation_technique", "primary_impact", "secondary_impact", "uncategorized"}


def _resolve(tid: str, revoked: dict[str, str]) -> str:
    seen = {tid}
    cur = tid
    while cur in revoked and revoked[cur] not in seen:
        cur = revoked[cur]
        seen.add(cur)
    return cur


def parse_ctid_kev(path: Path, revoked: dict[str, str]) -> GraphBatch:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    batch = GraphBatch()
    seen: set[tuple[str, str, str]] = set()
    for m in data.get("mapping_objects", []):
        cve = str(m.get("capability_id") or "").strip().upper()
        tid = str(m.get("attack_object_id") or "").strip().upper()
        if id_kind(cve) != "cve" or id_kind(tid) != "technique":
            continue
        tid = _resolve(tid, revoked)
        if id_kind(tid) != "technique":
            continue
        mt = m.get("mapping_type")
        if mt not in MAPPING_TYPES:
            mt = "uncategorized"
        if (cve, tid, mt) in seen:
            continue
        seen.add((cve, tid, mt))
        batch.edges.append(
            EdgeRow(
                "ENABLES",
                ("Vulnerability", cve),
                ("Technique", tid),
                "ctid",
                props={"mapping_type": mt},
            )
        )
    return batch
