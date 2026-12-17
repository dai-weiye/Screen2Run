"""Verify stage costs, grounding sensitivity and native editability from typed rows."""

from statistics import mean


def _screens(rows, count, name, key="screen"):
    screens = {row[key] for row in rows}
    if len(screens) != count or len(rows) != count:
        raise ValueError(f"Expected {count} distinct screens in {name}")
    return screens


def stage_costs(timing):
    """Average initial costs over all 60 screens per configuration, including failures."""
    expected = {
        "screen2run": ("Full", "4.65", "49,798", "36.8", "32.0", "16.4", "85.1"),
        "no_planning": ("No planning", "3.00", "23,976", "19.3", "28.9", "12.6", "60.9"),
        "no_review": ("No review", "2.85", "21,810", "23.6", "25.1", "8.6", "57.3"),
    }
    tasks = {arm: {} for arm in expected}
    replayed = set()
    for row in timing:
        arm, number = row["arm"], row["number"]
        if arm not in tasks or number in tasks[arm]:
            raise ValueError(f"Unknown configuration or duplicate screen {number} in {arm}")
        # No review adds the separately timed render and processing of the S3 draft.
        model, android, replay = row["model_s"], row["android_s"], row["replay_s"]
        total = row["recorded_s"] + replay
        local = total - model - android
        if min(model, android, local, replay, row["calls"], row["tokens"]) < 0:
            raise ValueError(f"Negative cost on screen {number} in {arm}")
        if replay:
            if arm != "no_review":
                raise ValueError(f"Unexpected replay on screen {number} in {arm}")
            replayed.add(number)
        tasks[arm][number] = (row["calls"], row["tokens"], model, android, local, total)

    screens = set(range(1, 61))
    if any(group.keys() != screens for group in tasks.values()) or len(replayed) != 54:
        raise ValueError("Expected three matched sets of 60 screens and 54 S3 replays")
    for number in screens - replayed:
        if tasks["no_review"][number] != tasks["screen2run"][number]:
            raise ValueError(f"Early failure costs differ on screen {number}")

    print("Configuration  Calls  Tokens  Model  Android  Local  Total")
    for arm, (label, *target) in expected.items():
        # Round each mean independently, including total wall time.
        calls, tokens, *times = map(mean, zip(*tasks[arm].values()))
        cells = [f"{calls:.2f}", f"{tokens:,.0f}", *(f"{value:.1f}" for value in times)]
        if cells != target:
            raise ValueError(f"{label} yielded {cells}, expected {target}")
        print(f"{label:14}", *(s.rjust(n) for s, n in zip(cells, (5, 7, 6, 8, 6, 6))))


def threshold_sensitivity(guard, clip):
    """Check the OCR guard and paired CLIP changes on the same initial deliveries."""
    if _screens(guard, 52, "guard") != _screens(clip, 52, "clip"):
        raise ValueError("Guard and CLIP measurements must cover the same screens")
    nodes = removed = fallback = eligible = restored = 0
    triggers = {t: set() for t in (20, 25, 30)}
    fields = ("initial_matches", "corrected_matches", "delivered_matches", "binding_only")
    for row in guard:
        screen = row["screen"]
        if not 0 <= row["unresolved"] <= row["nodes"]:
            raise ValueError(f"Invalid node counts on screen {screen}")
        nodes += row["nodes"]
        removed += row["unresolved"]
        fallback += any(
            row[axis + "_count"] < 3 or row[axis + "_span"] < 0.2 for axis in ("x", "y")
        )

        ref = row["reference_lines"]
        if ref == 0:
            if any(row[k] is not None for k in fields):
                raise ValueError(f"Unexpected guard measurements on screen {screen}")
            continue
        eligible += 1
        initial, corrected, delivered, observed = (row[k] for k in fields)
        if not all(m is not None and 0 <= m <= ref for m in (initial, corrected, delivered)):
            raise ValueError(f"Invalid OCR match counts on screen {screen}")
        # Compare recall losses in percentage points without rounding the fractions.
        for cutoff, cases in triggers.items():
            if 100 * (initial - corrected) >= cutoff * ref:
                cases.add(screen)
        if observed != (screen in triggers[25]) or (not observed and delivered != corrected):
            raise ValueError(f"Inconsistent guard decision on screen {screen}")
        restored += delivered - corrected

    if (fallback, removed, nodes, eligible) != (19, 36, 1322, 50):
        raise ValueError("Unexpected fallback, node or OCR eligibility totals")
    if not (triggers[20] == triggers[25] == triggers[30] and len(triggers[25]) == restored == 1):
        raise ValueError("Expected the same guard trigger and one recovered OCR match")

    variants = (
        "iou_02", "iou_04", "center_07", "center_09", "lower_minus_01", "lower_plus_01",
        "upper_25", "upper_35", "residual_6", "residual_10", "narrow_scale", "wide_scale",
        "guard_20", "guard_30",
    )
    for row in clip:
        if row.keys() != {"screen", "base", *variants}:
            raise ValueError(f"Expected the baseline and 14 CLIP variants on screen {row['screen']}")
        if not all(-1 <= row[k] <= 1 for k in ("base", *variants)):
            raise ValueError(f"Invalid CLIP score on screen {row['screen']}")
    shifts = {k: mean(row[k] - row["base"] for row in clip) for k in variants}
    worst = max(shifts, key=lambda k: abs(shifts[k]))
    if abs(shifts[worst]) > 0.00038:
        raise ValueError(f"Mean CLIP change for {worst} exceeds the reported bound")

    print(f"Axis fallback on {fallback}/{len(guard)} layouts. Removed {removed}/{nodes} nodes.")
    print(f"Binding alone on the same {len(triggers[25])}/{eligible} screens at 20, 25 and 30 "
          f"points. Recovered {restored} OCR match.")
    print(f"Largest absolute mean CLIP shift across {len(shifts)} settings "
          f"was {abs(shifts[worst]):.9f} ({worst}).")


def native_editability(controls, outputs, lines, edits):
    """Check archived XML controls, runtime mask tests and short button replacements."""
    # The human study uses its own screen IDs, separate from the 60-screen sample.
    _screens(controls, 35, "controls", "study_screen")
    if any(not 0 <= r["class_and_label_or_hint"] <= r["eligible_controls"] for r in controls):
        raise ValueError("Invalid human-study control counts")
    retained = sum(r["class_and_label_or_hint"] for r in controls)
    eligible = sum(r["eligible_controls"] for r in controls)
    if (retained, eligible) != (26, 46):
        raise ValueError(f"Unexpected control retention of {retained}/{eligible}")

    delivered = _screens(outputs, 52, "outputs")
    for row in outputs:
        tested = row["png_masked"]
        if row["ocr_lines"] < 0 or row["text_bounds_same"] != 1 or tested not in (0, 1):
            raise ValueError(f"Invalid text mask or line count on screen {row['screen']}")
        if row["png_bounds_same"] != (1 if tested else None):
            raise ValueError(f"Inconsistent PNG mask bounds on screen {row['screen']}")
    expected = {(r["screen"], i) for r in outputs for i in range(r["ocr_lines"])}
    if len(lines) != len(expected) or {(r["screen"], r["line"]) for r in lines} != expected:
        raise ValueError("Expected one measurement per OCR line in each output")
    masked = {r["screen"] for r in outputs if r["png_masked"]}
    if len(masked) != 24 or masked != {r["screen"] for r in lines if r["survived_text_mask"]}:
        raise ValueError("Expected PNG tests on the 24 outputs with surviving OCR lines")

    native = png = 0
    for row in lines:
        screen, line = row["screen"], row["line"]
        views, stayed = row["matching_text_views"], row["survived_text_mask"]
        text_pixels, covers = row["text_pixels"], row["covering_pngs"]
        lost, png_pixels = row["lost_after_png_mask"], row["png_pixels"]
        if stayed not in (0, 1) or min(views, text_pixels, covers) < 0:
            raise ValueError(f"Invalid text mask on screen {screen}, line {line}")
        if screen in masked:
            if lost not in (0, 1) or png_pixels is None or png_pixels < 0:
                raise ValueError(f"Invalid PNG mask on screen {screen}, line {line}")
        elif covers or lost is not None or png_pixels is not None:
            raise ValueError(f"Unexpected PNG measurement on screen {screen}, line {line}")
        if views and not stayed and text_pixels:
            native += 1
        elif stayed and covers and lost and png_pixels:
            png += 1
    other = len(lines) - native - png
    if (len(lines), native, png, other) != (587, 326, 46, 215):
        raise ValueError("Unexpected OCR classification totals")

    _screens(edits, 35, "edits")
    screens = local = 0
    for row in edits:
        screen, buttons = row["screen"], row["eligible_buttons"]
        if row["delivered"] != (screen in delivered) or buttons < 0:
            raise ValueError(f"Invalid delivery or button count on screen {screen}")
        if row["attempted"] != (buttons > 0) or row["attempted"] > row["delivered"]:
            raise ValueError(f"Inconsistent edit eligibility on screen {screen}")
        inside, outside = row["changed_inside"], row["changed_outside"]
        if buttons:
            screens += 1
            if row["relabeled"] == row["same_bounds"] == 1 and inside > 0 and outside == 0:
                local += 1
        elif any(v is not None for v in (row["relabeled"], row["same_bounds"], inside, outside)):
            raise ValueError(f"Unexpected edit measurements on screen {screen}")
    if (local, screens) != (18, 18):
        raise ValueError(f"Unexpected short edit result of {local}/{screens}")

    print(f"Human-study XML | {retained}/{eligible} controls retained class and label or hint.")
    print(f"OCR | {len(lines)} lines across {len(outputs)} outputs, "
          f"{native} native, {png} PNG-dependent, {other} unclassified.")
    print(f"PNG masking | {len(masked)}/{len(outputs)} outputs.")
    print(f"Short edits | {local}/{screens} eligible screens changed only inside fixed bounds.")
