"""ATT&CK Navigator layer export."""

from __future__ import annotations

from collections.abc import Iterable

COLOR = "#e60d0d"


def navigator_layer(
    technique_uids: Iterable[str], *, name: str, attack_version: str
) -> dict:
    """Navigator 5.1 / layer 4.5 JSON highlighting the given techniques (deduped, sorted)."""
    return {
        "name": name,
        "versions": {
            "attack": attack_version.split(".")[0],
            "navigator": "5.1.0",
            "layer": "4.5",
        },
        "domain": "enterprise-attack",
        "techniques": [
            {"techniqueID": t, "score": 1, "color": COLOR}
            for t in sorted(set(technique_uids))
        ],
        "gradient": {"colors": ["#ffffff", COLOR], "minValue": 0, "maxValue": 1},
    }
