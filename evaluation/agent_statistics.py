"""Recompute comparisons from measurements, retaining both initial and recovered tasks."""

from collections import Counter
from statistics import fmean

import numpy as np

SR = "screen2run"
AGENTS = ("openhands", "opencode", "codex", "claude")
METHODS = (SR, *AGENTS)
METRICS = (
    "block_match",
    "text_similarity",
    "position_similarity",
    "color_similarity",
    "clip",
    "ssim",
    "mae",
    "wall_s",
    "cny",
)
RESOURCES = ("calls", "render_attempts", "cache_hit", "cache_miss", "output_tokens", "wall_s")
# Values printed in the response, in METRICS order. Used only as test targets.
EXPECTED = (
    (0.8894, 0.9091, 0.9344, 0.9092, 0.9383, 0.8877, 17.57, 95.3, 0.1038),
    (0.8352, 0.9062, 0.8518, 0.9023, 0.8546, 0.7760, 32.55, 80.6, 0.0454),
    (0.8244, 0.9081, 0.8536, 0.8858, 0.8577, 0.7484, 36.02, 90.6, 0.0781),
    (0.7587, 0.8915, 0.8457, 0.9025, 0.8547, 0.7657, 33.40, 100.0, 0.0902),
    (0.8487, 0.9078, 0.8537, 0.8977, 0.8670, 0.7659, 32.42, 78.9, 0.0378),
)


def key(r):
    return r["number"], r["arm"]


def interval(values, splits, seed):
    """Resample whole screens within each dataset, with one weight per screen."""
    rng = np.random.default_rng(seed)
    draws = np.zeros(10000)
    for group in ("Easy", "Real", "Unseen"):
        v = np.array([values[i] for i in sorted(values) if splits[i] == group])
        draws += rng.choice(v, size=(len(draws), len(v))).sum(axis=1)
    limits = np.quantile(draws / len(values), [0.025, 0.975])
    return tuple(round(float(x), 3) for x in (fmean(values.values()), *limits))


def comparisons(runs, splits):
    """Keep first valid deliveries and charge cumulative costs for recovered tasks."""
    initial, updates = {}, {}
    for row in runs:
        r = row.copy()
        i, m = key(r)
        target = initial if r["phase"] == "initial" else updates
        assert (i, m) not in target
        assert all(r[k] >= 0 for k in RESOURCES)
        r["cny"] = (0.02 * r["cache_hit"] + r["cache_miss"] + 4 * r["output_tokens"]) / 1e6
        if r["result"] != "delivered":
            assert all(r[k] == 0 for k in METRICS[:6]) and r["mae"] == 255
        target[i, m] = r
    assert set(initial) == {(i, m) for i in splits for m in METHODS}
    failed = {k for k, r in initial.items() if r["result"] != "delivered"}
    assert set(updates) == failed
    assert Counter(r["phase"] for r in updates.values()) == {
        "format_retry": 6,
        "xml_repair": 2,
        "guided_retry": 5,
    }
    for k, end in updates.items():
        assert end["result"] == "delivered"
        assert (k[1] != SR) == (end["phase"] == "guided_retry")
        # A guided retry starts with a new allowance. Screen2Run uses cumulative limits.
        prior = initial[k] if k[1] != SR else dict.fromkeys(RESOURCES, 0)
        extra = {j: end[j] - prior[j] for j in RESOURCES}
        assert all(end[j] >= initial[k][j] for j in RESOURCES)
        assert extra["calls"] <= 12 and extra["render_attempts"] <= 3
        assert extra["wall_s"] <= 1800
        assert sum(extra[j] for j in ("cache_hit", "cache_miss", "output_tokens")) <= 512000
    final = initial | updates
    for phase, data in (("Initial", initial), ("After recovery", final)):
        print("\n" + phase + " | n=60 per method | " + " ".join(METRICS))
        for m, expected in zip(METHODS, EXPECTED):
            cells = [fmean(data[i, m][k] for i in splits) for k in METRICS]
            row = [f"{x:.{n}f}" for x, n in zip(cells, [4] * 6 + [2, 1, 4])]
            print(f"{m:12}", *row)
            if data is final:
                assert tuple(map(float, row)) == expected
    for agent, metric, target in (
        ("claude", "clip", (0.071, 0.047, 0.097)),
        ("opencode", "text_similarity", (0.001, -0.048, 0.047)),
    ):
        delta = {i: final[i, SR][metric] - final[i, agent][metric] for i in splits}
        result = interval(delta, splits, 95020261217)
        print("Screen2Run minus", agent, metric, "(mean, lower, upper)", result)
        assert result == target
    return initial


def diagnostics(initial, splits, rows, offsets):
    """Evaluate all five methods on shared initial renders under the same eligibility rules."""
    joint = {i for i in splits if all(initial[i, m]["result"] == "delivered" for m in METHODS)}
    assert len(joint) == 50 and len(rows) == 250
    assert {key(r) for r in rows} == {(i, m) for i in joint for m in METHODS}
    labels = [r for r in offsets if all(r[m] is not None for m in METHODS)]
    screens = {r["number"] for r in labels}
    assert len(labels) == len({(r["number"], r["line"]) for r in labels}) == 138
    assert len(screens) == 37 and screens <= joint
    print(
        "\nInitial diagnostics | OCR gaps/48, paired regions/31, center error (%), improved labels/138"
    )
    for m in METHODS:
        text = [r for r in rows if r["arm"] == m and r["guard_ref"] > 0]
        crops = [r for r in rows if r["arm"] == m and r["regions"] is not None]
        assert len(text) == 48 and len(crops) == 10 and sum(r["regions"] for r in crops) == 31
        gaps = sum(4 * r["guard_missed"] >= r["guard_ref"] for r in text)
        paired = sum(r["paired"] for r in crops)
        error = fmean(fmean(r[m] for r in labels if r["number"] == i) for i in screens)
        lower = None
        if m != SR:
            after = m + "_if"
            lower = sum(r[after] < r[m] - 1e-12 for r in labels if r[after] is not None)
        print(f"{m:12}", gaps, paired, f"{100 * error:.2f}", lower if m != SR else "-")
        yield gaps, paired, round(100 * error, 2), lower


def intervention(initial, splits, rows, costs):
    """Compare initial, filled and geometry-restored layouts, averaging within each screen first."""
    edits = {key(r): r for r in rows}
    assert len(rows) == len(edits) == 287
    assert set(edits) == {k for k, r in initial.items() if r["result"] == "delivered"}
    corrected = {i: r["clip"] - r["restored_clip"] for (i, m), r in edits.items() if m == SR}
    assert len(corrected) == 52
    assert all(initial[i, SR]["clip"] == edits[i, SR]["clip"] for i in corrected)
    geometry = interval(corrected, splits, 950)
    print("\nScreen2Run geometry (n=52), CLIP", geometry)
    assert geometry == (0.038, 0.023, 0.052)
    keys = [k for k in edits if k[1] != SR]
    assert len(keys) == 235
    for metric in (*METRICS[:5], "geometry"):
        if metric == "geometry":
            delta = {k: edits[k]["clip"] - edits[k]["restored_clip"] for k in keys}
        else:
            delta = {k: edits[k][metric] - initial[k][metric] for k in keys}
            per_agent = [fmean(v for (_, a), v in delta.items() if a == m) for m in AGENTS]
            print(metric, "agent mean changes", *(f"{x:+.4f}" for x in per_agent))
            assert min(per_agent) > 0
        by_screen = {i: fmean(v for (n, _), v in delta.items() if n == i) for i in splits}
        result = interval(by_screen, splits, 950)
        print(metric, "screen-weighted change", result)
        if metric == "clip":
            assert result == (0.055, 0.037, 0.075)
            wins = sum(x > 1e-12 for x in delta.values()), sum(x > 1e-12 for x in by_screen.values())
            assert wins == (176, 52)
            print("CLIP improved on", wins[0], "of 235 outputs and", wins[1], "of 60 screens")
        if metric == "position_similarity":
            assert result == (0.088, 0.071, 0.107)
        if metric == "geometry":
            assert result[0] == 0.037
    assert {r["arm"]: r["n"] for r in costs} == Counter(m for _, m in keys)
    seconds = sum(v for r in costs for k, v in r.items() if k.endswith("_s")) / len(keys)
    print(f"Processing time: {seconds:.1f} s/layout")
    assert round(seconds, 1) == 21.5


def verify(runs, audit, filling):
    """Recompute the two endpoint tables and analyses on the original outputs."""
    screens = audit["screens"]
    splits = {r["number"]: r["split"] for r in screens}
    assert len(screens) == 60 and set(splits) == set(range(1, 61))
    assert Counter(splits.values()) == {"Easy": 25, "Real": 25, "Unseen": 10}
    initial = comparisons(runs, splits)
    counts = list(diagnostics(initial, splits, audit["measurements"], audit["labels"]))
    assert counts == [
        (3, 8, 0.47, None),
        (10, 1, 10.25, 119),
        (13, 4, 8.33, 127),
        (21, 1, 10.76, 114),
        (11, 3, 8.75, 118),
    ]
    intervention(initial, splits, filling["layouts"], filling["processing"])
