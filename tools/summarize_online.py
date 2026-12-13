"""Summarize wrist-only paired A/B/C/D episode receipts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np


GROUPS = "ABCD"


def summarize(raw):
    protocol = raw["protocol"]
    rows = raw["rows"]
    if len({(r["task"], r["seed"], r["group"]) for r in rows}) != len(rows):
        raise ValueError("duplicate episode receipts")
    matched = {}
    for task, seed in protocol["layouts"]:
        block = [r for r in rows if (r["task"], r["seed"]) == (task, seed)]
        reason = None
        if {r["group"] for r in block} != set(GROUPS):
            reason = "incomplete_block"
        elif not all(r["eligible"] for r in block):
            reason = "ineligible_episode"
        elif not all(r.get("wrist_sha256") for r in block) or len({r["wrist_sha256"] for r in block}) != 1:
            reason = "different_initial_wrist_image"
        elif not all(np.allclose(r["initial_state"], block[0]["initial_state"], atol=1e-7, rtol=0) for r in block):
            reason = "different_initial_state"
        matched[(task, seed)] = reason

    def metric(block, key):
        values = [r[key] for r in block if r.get(key) is not None]
        return {"n": len(values), "median": median(values) if values else None, "max": max(values) if values else None}

    groups = {}
    paired = [r for r in rows if (r["task"], r["seed"]) in matched and matched[(r["task"], r["seed"])] is None]
    for group in GROUPS:
        block = [r for r in paired if r["group"] == group]
        groups[group] = {
            "matched_episodes": len(block),
            "successes": sum(r.get("native_success") is True for r in block),
            "inspection_episodes": sum(r["inspection_moves"] > 0 for r in block),
            "depth_episodes": sum(r["depth_calls"] > 0 for r in block),
            "first_localization_methods": dict(Counter(
                r["first_localization"]["method"] if r["first_localization"] else "unreported" for r in block)),
            **{key: metric(block, key) for key in (
                "first_anchor_surface_error_cm", "physical_steps", "inspection_steps", "model_tool_turns", "seconds",
            )},
        }
    return {
        "protocol": protocol,
        "receipts": len(rows),
        "eligible_before_matching": sum(r["eligible"] for r in rows),
        "matched_layouts": sum(reason is None for reason in matched.values()),
        "layout_checks": [{"task": task, "seed": seed, "exclusion": reason}
                          for (task, seed), reason in matched.items()],
        "groups": groups,
        "episodes": [{k: v for k, v in r.items() if k not in ("initial_state", "error")} for r in rows],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.receipts.read_text())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
