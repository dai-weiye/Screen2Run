#!/usr/bin/env python3
"""Recompute numerical statistics from the included anonymous score records.

No project helper, screenshot, OCR engine, model, rendering device or network
is used. Run from any directory with Python, NumPy and SciPy installed.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.stats import wilcoxon

ARMS = ("ours", "layoutcoder", "dcgen")
SCOPES = {"All": 120, "Easy": 50, "Real": 50, "Unseen": 20}
FIELDS = ("ours_mean", "baseline_mean", "mean_gain", "direction",
          "paired_better_equal_worse", "identical_pairs", "wilcoxon_statistic",
          "p", "paired_mean_ci95", "cliffs_delta_distributional", "p_holm",
          "supported_benefit", "supported_harm")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calculate(rows, metrics, ids):
    if len(ids) != 120 or len(set(ids)) != 120 or len(rows) != 360:
        raise ValueError("Expected the complete fixed120-by-three grid")
    grid = {(r["arm"], r["screen_id"]): r for r in rows}
    if len(grid) != 360 or set(grid) != {(a, s) for a in ARMS for s in ids}:
        raise ValueError("Missing, duplicate or foreign score record")
    for arm in ARMS:
        if Counter(grid[arm, s]["split"] for s in ids) != Counter(Easy=50, Real=50, Unseen=20):
            raise ValueError("Incorrect split denominators")
        for sid in ids:
            if grid[arm, sid]["split"] != grid["ours", sid]["split"]:
                raise ValueError("Paired split labels differ")
            for metric in metrics:
                value = grid[arm, sid][metric]
                low = -1 if metric in ("clip", "ssim") else 0
                high = 255 if metric == "mae" else 1
                if type(value) not in (float, int) or not math.isfinite(value) or not low-1e-12 <= value <= high+1e-12:
                    raise ValueError("Missing, nonfinite or out-of-range measurement")
    result = {}
    for scope, expected_n in SCOPES.items():
        selected = [s for s in ids if scope == "All" or grid["ours", s]["split"] == scope]
        n = len(selected)
        if n != expected_n:
            raise ValueError("Scope denominator differs")
        draws = np.random.default_rng(20261004).integers(0, n, (2000, n))
        comparisons = {}
        for baseline in ARMS[1:]:
            cells = {}
            for metric in metrics:
                a = np.array([grid["ours", s][metric] for s in selected], dtype=float)
                b = np.array([grid[baseline, s][metric] for s in selected], dtype=float)
                sign = -1 if metric == "mae" else 1
                d = sign * (a-b)
                test = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto") if np.any(d != 0) else None
                gain = math.fsum(d)/n
                interval = np.percentile(d[draws].sum(axis=1)/n, [2.5, 97.5]).tolist()
                # Direct cross-distribution enumeration, independent of the
                # project's sorted-count Cliff delta implementation.
                effect = sign * float(np.sign(a[:, None]-b[None, :]).sum())/(n*n)
                cells[metric] = {
                    "ours_mean": math.fsum(a)/n, "baseline_mean": math.fsum(b)/n,
                    "mean_gain": gain,
                    "direction": "ours_higher_quality" if gain > 0 else "ours_lower_quality" if gain < 0 else "equal_mean",
                    "paired_better_equal_worse": [int((d>0).sum()), int((d==0).sum()), int((d<0).sum())],
                    "identical_pairs": bool(np.all(d==0)),
                    "wilcoxon_statistic": float(test.statistic) if test else 0.0,
                    "p": float(test.pvalue) if test else 1.0,
                    "paired_mean_ci95": interval,
                    "cliffs_delta_distributional": effect,
                }
            ranked = sorted(metrics, key=lambda m: cells[m]["p"])
            running = 0.0
            for rank, metric in enumerate(ranked):
                running = max(running, min(1.0, cells[metric]["p"]*(len(metrics)-rank)))
                cells[metric]["p_holm"] = running
            for cell in cells.values():
                cell["supported_benefit"] = cell["mean_gain"] > 0 and cell["p_holm"] < .05 and cell["paired_mean_ci95"][0] > 0
                cell["supported_harm"] = cell["mean_gain"] < 0 and cell["p_holm"] < .05 and cell["paired_mean_ci95"][1] < 0
            comparisons[baseline] = {"contrast": "ours vs " + baseline, "metrics": cells}
        result[scope] = {"n": n, "comparisons": comparisons}
    return result


def compare(calculated, saved):
    maximum = 0.0
    checked = 0
    for scope, group in calculated.items():
        for baseline, comparison in group["comparisons"].items():
            for metric, cell in comparison["metrics"].items():
                expected = saved["by_split"][scope]["comparisons"][baseline]["metrics"][metric]
                for field in FIELDS:
                    actual, target = cell[field], expected[field]
                    if type(actual) is float:
                        error = abs(actual-target)
                    elif field == "paired_mean_ci95":
                        error = max(abs(x-y) for x, y in zip(actual, target))
                    else:
                        if actual != target:
                            raise ValueError(f"Mismatch: {scope}/{baseline}/{metric}/{field}")
                        continue
                    maximum = max(maximum, error)
                    if not math.isfinite(error) or error > 1e-12:
                        raise ValueError(f"Numerical mismatch: {scope}/{baseline}/{metric}/{field}: {error}")
                checked += 1
    cells = [c for g in calculated.values() for x in g["comparisons"].values() for c in x["metrics"].values()]
    return {"cells_checked": checked, "maximum_absolute_error": maximum,
            "positive_mean": sum(c["mean_gain"] > 0 for c in cells),
            "negative_mean": sum(c["mean_gain"] < 0 for c in cells),
            "supported_benefits": sum(c["supported_benefit"] for c in cells),
            "supported_harms": sum(c["supported_harm"] for c in cells)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    manifest = json.loads((args.directory/"manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if sha(args.directory/name) != expected:
            raise ValueError("Package SHA mismatch: " + name)
    protocol = json.loads((args.directory/"protocol.json").read_text())
    report = {"status": "passed", "numpy": np.__version__, "scipy": scipy.__version__, "datasets": {}}
    for name, entry in manifest["datasets"].items():
        rows = json.loads((args.directory/entry["scores"]).read_text())
        stats = json.loads((args.directory/entry["statistics"]).read_text())
        report["datasets"][name] = compare(calculate(rows, stats["metrics"], protocol["ordered_screen_ids"]), stats)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
