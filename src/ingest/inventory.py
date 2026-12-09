from __future__ import annotations

import random

from src.graphmodel import EdgeRow, GraphBatch, NodeRow

ROLES = ["vpn", "fw", "web", "mail", "dc", "db", "file", "jump", "ci", "proxy"]
CRITICALITIES = ["low", "medium", "high", "critical"]
KEV_SHARE = 0.7


def generate_inventory(
    products: list[dict], n_assets: int = 60, seed: int = 7
) -> tuple[GraphBatch, list[dict]]:
    """Synthetic org inventory; deterministic per seed. Products: {uid, name, kev_cve_count, versions?}."""
    rng = random.Random(seed)
    kev = [p for p in products if p.get("kev_cve_count", 0) > 0]
    other = [p for p in products if p.get("kev_cve_count", 0) <= 0]
    if not products:
        raise ValueError("generate_inventory needs at least one product")
    n_kev = round(n_assets * KEV_SHARE) if kev and other else (n_assets if kev else 0)

    batch = GraphBatch()
    rows: list[dict] = []
    counters: dict[str, int] = {}
    kinds = [True] * n_kev + [False] * (n_assets - n_kev)
    rng.shuffle(kinds)
    for from_kev in kinds:
        prod = rng.choice(kev if from_kev else other)
        role = rng.choice(ROLES)
        counters[role] = counters.get(role, 0) + 1
        hostname = f"{role}-{counters[role]:02d}"
        criticality = rng.choice(CRITICALITIES)
        internet_facing = rng.random() < (
            0.8 if role in {"vpn", "fw", "web", "mail", "proxy"} else 0.1
        )
        versions = prod.get("versions")
        version = rng.choice(versions) if versions else None
        batch.nodes.append(
            NodeRow(
                "Asset",
                f"asset:{hostname}",
                {
                    "hostname": hostname,
                    "role": role,
                    "criticality": criticality,
                    "internet_facing": internet_facing,
                    "synthetic": True,
                },
            )
        )
        batch.edges.append(
            EdgeRow(
                "RUNS",
                ("Asset", f"asset:{hostname}"),
                ("Product", prod["uid"]),
                "org",
                props={"version": version} if version else {},
            )
        )
        rows.append(
            {
                "hostname": hostname,
                "role": role,
                "criticality": criticality,
                "internet_facing": internet_facing,
                "product_uid": prod["uid"],
                "product_name": prod["name"],
                "version": version or "",
            }
        )
    return batch, rows
