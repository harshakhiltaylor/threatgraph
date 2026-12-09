from __future__ import annotations

import json
from pathlib import Path

from src.config import Settings
from src.graphmodel import EdgeRow, GraphBatch, NodeRow
from src.ids import extract_ids

SOURCE = "attack"

LABEL_BY_TYPE = {
    "x-mitre-tactic": "Tactic",
    "attack-pattern": "Technique",
    "intrusion-set": "ThreatActor",
    "malware": "Software",
    "tool": "Software",
    "campaign": "Campaign",
    "course-of-action": "Mitigation",
    "x-mitre-detection-strategy": "DetectionStrategy",
    "x-mitre-analytic": "Analytic",
    "x-mitre-data-component": "DataComponent",
}

REL_TYPE = {
    "subtechnique-of": "SUBTECHNIQUE_OF",
    "uses": "USES",
    "attributed-to": "ATTRIBUTED_TO",
    "mitigates": "MITIGATES",
    "detects": "DETECTS",
}

EXPLOITER_LABELS = {"ThreatActor", "Campaign", "Software"}


def _load(bundle_path: Path) -> list[dict]:
    return json.loads(Path(bundle_path).read_text(encoding="utf-8"))["objects"]


def _ext(obj: dict) -> dict | None:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref
    return None


def _dead(obj: dict) -> bool:
    return bool(obj.get("revoked") or obj.get("x_mitre_deprecated"))


def _aliases(obj: dict, key: str, name: str) -> list[str]:
    return [a for a in obj.get(key, []) if a != name]


def _props(obj: dict, label: str, ref: dict, version: str) -> dict:
    name = obj.get("name", "")
    p: dict = {
        "name": name,
        "description": obj.get("description", ""),
        "stix_id": obj["id"],
    }
    if label == "Technique":
        p.update(
            is_subtechnique=bool(obj.get("x_mitre_is_subtechnique", False)),
            platforms=list(obj.get("x_mitre_platforms", [])),
            url=ref.get("url", ""),
            attack_version=version,
        )
    elif label == "ThreatActor":
        p["aliases"] = _aliases(obj, "aliases", name)
    elif label == "Software":
        p["aliases"] = _aliases(obj, "x_mitre_aliases", name)
        p["kind"] = "malware" if obj["type"] == "malware" else "tool"
    elif label == "Tactic":
        p["shortname"] = obj.get("x_mitre_shortname", "")
    elif label in {"DetectionStrategy", "Analytic", "DataComponent"}:
        p["platforms"] = list(obj.get("x_mitre_platforms", []))
    return p


def parse_attack(bundle_path: Path, version: str) -> GraphBatch:
    objects = _load(bundle_path)
    batch = GraphBatch()
    by_stix: dict[str, tuple[str, str]] = {}
    tactics_by_short: dict[str, str] = {}

    for obj in objects:
        label = LABEL_BY_TYPE.get(obj["type"])
        ref = _ext(obj)
        if not label or ref is None or _dead(obj):
            continue
        uid = ref["external_id"]
        by_stix[obj["id"]] = (label, uid)
        if label == "Tactic":
            tactics_by_short[obj.get("x_mitre_shortname", "")] = uid
        batch.nodes.append(NodeRow(label, uid, _props(obj, label, ref, version)))

    def edge(
        type_: str,
        src: tuple[str, str],
        dst: tuple[str, str],
        props: dict | None = None,
    ):
        batch.edges.append(EdgeRow(type_, src, dst, SOURCE, props or {}))

    for obj in objects:
        node = by_stix.get(obj["id"])
        if node is None:
            continue
        if node[0] == "Technique":
            for phase in obj.get("kill_chain_phases", []):
                tac = tactics_by_short.get(phase.get("phase_name"))
                if tac:
                    edge("IN_TACTIC", node, ("Tactic", tac))
        elif node[0] == "DetectionStrategy":
            for aref in obj.get("x_mitre_analytic_refs", []):
                if aref in by_stix:
                    edge("HAS_ANALYTIC", node, by_stix[aref])
        elif node[0] == "Analytic":
            seen: set[str] = set()
            for lsr in obj.get("x_mitre_log_source_references", []):
                dref = lsr.get("x_mitre_data_component_ref")
                if dref in by_stix and dref not in seen:
                    seen.add(dref)
                    edge("USES_DATA", node, by_stix[dref])

    exploit_cves: set[str] = set()
    for obj in objects:
        if obj["type"] != "relationship" or _dead(obj):
            continue
        rtype = REL_TYPE.get(obj["relationship_type"])
        src, dst = by_stix.get(obj["source_ref"]), by_stix.get(obj["target_ref"])
        if rtype is None or src is None or dst is None:
            continue
        props: dict = {}
        if rtype == "USES":
            props = {
                "procedure": obj.get("description", ""),
                "refs": [
                    r["url"] for r in obj.get("external_references", []) if r.get("url")
                ],
            }
        edge(rtype, src, dst, props)
        if rtype == "USES" and src[0] in EXPLOITER_LABELS and obj.get("description"):
            for cve in sorted(extract_ids(obj["description"])["cve"]):
                exploit_cves.add(cve)
                edge(
                    "EXPLOITS",
                    src,
                    ("Vulnerability", cve),
                    {"procedure": obj["description"]},
                )

    batch.nodes.extend(
        NodeRow("Vulnerability", cve, {}) for cve in sorted(exploit_cves)
    )
    return batch


def revoked_map(bundle_path: Path) -> dict[str, str]:
    objects = _load(bundle_path)
    ext_by_stix: dict[str, str] = {}
    dead: dict[str, bool] = {}
    for obj in objects:
        ref = _ext(obj)
        if ref:
            ext_by_stix[obj["id"]] = ref["external_id"]
            dead[obj["id"]] = _dead(obj)
    nxt = {
        o["source_ref"]: o["target_ref"]
        for o in objects
        if o["type"] == "relationship" and o["relationship_type"] == "revoked-by"
    }
    out: dict[str, str] = {}
    for start in nxt:
        if start not in ext_by_stix:
            continue
        cur, seen = start, {start}
        while cur in nxt and nxt[cur] not in seen:
            cur = nxt[cur]
            seen.add(cur)
        if cur in nxt or cur not in ext_by_stix or dead.get(cur):
            continue  # cycle or chain ends at unknown/dead object
        out[ext_by_stix[start]] = ext_by_stix[cur]
    return out


def save_revoked_map(mapping: dict[str, str], settings: Settings) -> Path:
    path = settings.data_dir / "processed" / "attack_revoked.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mapping, indent=2, sort_keys=True), encoding="utf-8")
    return path
