"""Verify the 60-screen agent study offline against its recorded measurements."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_statistics
import layout_statistics

DATA = Path(__file__).resolve().parents[1] / "data"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def check_cohort(screens, runs, timing):
    """Join sample order, benchmark IDs and input hashes to the original release."""
    files = (DATA / "screen_lists/agents_60.txt").read_text(encoding="ascii").splitlines()
    pool = load("screen_lists/screens.json")["screens"]
    original = {r["file"]: r for r in pool}
    human = {r["screen_id"] for r in load("human_study/stimuli_manifest.json")["items"]}
    assert len(pool) == len(original) == 600
    assert len(screens) == len(files) == len(set(files)) == 60
    assert len({r["sha256"] for r in screens}) == 60
    for number, row in enumerate(screens, 1):
        assert row["number"] == number
        source = original[files[number - 1]]
        assert source["sha256"] == row["sha256"] and source["split"] == row["split"]
        assert not source["backbone_subset"] and source["screen_id"] not in human
    for row in runs + timing:
        assert 1 <= row["number"] <= len(files)
        source = original[files[row["number"] - 1]]
        assert row["screen_id"] == source["screen_id"] and row["split"] == source["split"]
    print("Verified 60 input hashes, dataset assignments and cohort exclusions.")


def check_alignment(runs, timing, sensitivity, native):
    """Ensure every component uses the intended original deliveries."""
    full = {r["number"]: r for r in runs if r["arm"] == "screen2run" and r["phase"] == "initial"}
    delivered = {i for i, r in full.items() if r["result"] == "delivered"}
    for rows in (sensitivity["guard"], sensitivity["clip"], native["outputs"]):
        assert len(rows) == len(delivered) and {r["screen"] for r in rows} == delivered
    for row in sensitivity["clip"]:
        assert row["base"] == full[row["screen"]]["clip"]
    for row in timing:
        if row["arm"] == "screen2run":
            old = full[row["number"]]
            assert row["calls"] == old["calls"]
            assert row["tokens"] == old["cache_hit"] + old["cache_miss"] + old["output_tokens"]
            assert abs(row["recorded_s"] - old["wall_s"]) < 1e-6
    apps = {i for i, row in full.items() if row["split"] != "Easy"}
    assert apps == {r["screen"] for r in native["edits"]}


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions to run this verification.")
    runs = load("results/agent_rows.json")
    audit = load("results/agent_diagnostics.json")
    filling = load("results/image_filling.json")
    timing = load("results/stage_cost_rows.json")
    sensitivity = load("results/grounding_sensitivity.json")
    native = load("results/native_editability.json")
    check_cohort(audit["screens"], runs, timing)
    check_alignment(runs, timing, sensitivity, native)
    agent_statistics.verify(runs, audit, filling)
    print("\nStage costs, initial runs")
    layout_statistics.stage_costs(timing)
    print("\nGrounding sensitivity")
    layout_statistics.threshold_sensitivity(sensitivity["guard"], sensitivity["clip"])
    print("\nNative text and controls")
    layout_statistics.native_editability(
        native["controls"], native["outputs"], native["lines"], native["edits"]
    )
    print("All agent and layout checks passed.")


if __name__ == "__main__":
    main()
