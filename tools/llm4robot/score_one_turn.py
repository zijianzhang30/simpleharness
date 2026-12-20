"""Score a development milestone from finalized L3-02 receipts, offline only."""
import argparse
import json
import math
from pathlib import Path


def _turn(criteria):
    value = criteria["relative_turn_rad"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("invalid native relative_turn_rad")
    return value


def score(result, events=None):
    """Native progress is signed, already unwrapped and gated by pickup and dual grip."""
    if (result["task_id"] != "L3-02" or result["status"] != "finished"
            or result["evaluation_validity"] != "valid" or result["task_evaluated"] is not True):
        raise ValueError("expected a valid finalized L3-02 evaluation")
    final = result["assessment"]["metrics"]["criteria"]
    angle = _turn(final)
    peak = angle
    first = None
    if events is not None:
        decision = 0
        last = None
        for event in events:
            if event["event"] == "decision":
                decision = event["step"]
            if event["event"] != "physics" or not event.get("evaluation"):
                continue
            criteria = event["evaluation"]["metrics"].get("criteria")
            if not criteria:
                continue
            last = _turn(criteria)
            peak = max(peak, last)
            if first is None and last >= math.tau:
                first = decision
        if last is None or not math.isclose(last, angle, rel_tol=0, abs_tol=1e-9):
            raise ValueError("physics log and final receipt disagree")
    return dict(one_turn_success=peak >= math.tau if events is not None or angle >= math.tau else None,
                first_crossing_decision=first, peak_deg=math.degrees(peak) if events is not None else None,
                final_deg=math.degrees(angle), final_one_turn=angle >= math.tau,
                final_rise_mm=1000 * final["relative_rise_m"], detached=final["nut_detached"],
                native_success=result["success"])


def evaluate(folder):
    result = json.loads((folder / "result.json").read_bytes())
    with (folder / "episode.jsonl").open() as stream:
        return score(result, map(json.loads, stream))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({str(p): evaluate(p) for p in args.folders}, indent=2, allow_nan=False))
