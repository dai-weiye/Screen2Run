# Numerical supplementary evidence

This package preserves three distinct experiments on the fixed 120-screen
cohort (50 Easy, 50 Real, 20 Unseen), with all three methods and no removed
score records. It contains numerical measurements and statistical evidence.
It contains no screenshots, crops, prompts, credentials or local source paths.

* `shared_assets_v1`: the original shared-candidate-pool and asset-binder control.
* `ocr_sensitivity_v2`: four block metrics re-evaluated with PaddleOCR on the
  original RQ1 final renderings. Every method retains only regions with
  nonempty recognized text. This is not an evaluation of shared-assets outputs.
* `terminal_refinement_v13`: a later native-text and terminal-visibility variant
  of the controlled pipelines. The cohort had already informed optimization;
  these results are exploratory development-set evidence, not a new holdout.
  Neither the original shared-assets experiment nor RQ1--RQ4 is replaced.

## Recompute statistics

Run `python3 recompute_statistics.py` with NumPy and SciPy installed. The
script checks package SHA-256 identities, validates every paired score and
split denominator, independently recomputes means, paired Wilcoxon tests,
Holm-adjusted p values, distributional Cliff's delta and paired bootstrap
intervals, and compares every statistical cell with the saved results. It
imports no project helper. The export manifest records the versions used for
verification; `method=auto` in SciPy can change across versions.

For each baseline and each scope (All, Easy, Real, Unseen), Holm correction
covers seven metrics for the shared-assets and terminal-refinement experiments,
and four metrics for OCR sensitivity. There is no cross-scope or
across-candidate-search adjustment. Tests are two-sided, with `zero_method=wilcox`
and `method=auto`; an all-zero difference vector has p=1. Positive gain means
ours-minus-baseline except MAE, which uses baseline-minus-ours. Cliff's delta
uses all cross-arm score pairs and is not a paired effect size. Bootstrap
intervals are pointwise 95% percentile intervals from 2,000 paired screen
resamples, using NumPy `default_rng(20261004)` reset within each scope. The
ordered screen identifiers in `protocol.json` preserve the seeded draws.
Inferential benefit requires a positive unrounded mean gain, Holm p<0.05 and
a positive lower interval endpoint; harm uses the corresponding negative rule.
Values within 1e-12 of a numerical bound are retained without clipping.

The V13 scores contain 54 favorable and two unfavorable means across 56
contrasts, with 43 supported benefits and no supported harm. Aggregate MAE is
27.52 versus 31.38 for LayoutCoder and 48.76 for DCGen. All seven aggregate
contrasts favor V13 with the stated inferential support. Real MAE is lower
than LayoutCoder's without inferential support. LayoutCoder retains higher
SSIM and lower MAE on Unseen. V13 changes two ours screens relative to V12,
with mixed local effects; the other 118 ours score vectors and all 240
baseline vectors are identical to V12. Baseline source XML/resources/reference
are identical to V1, but V6 recaptures changed three score vectors per baseline;
V13-minus-V1 differences cannot all be attributed to candidate refinements.

## Scope of reproducibility

This package reproduces **statistics from recorded scores**. It does not
reproduce model generation, image extraction, emulator captures or scoring
from images, and a successful statistical check does not establish untouched
holdout performance. The recorded pixel protocol masks the top 4.5% with the
same reference-derived fill, resizes generated RGB to the reference using
bilinear interpolation, measures grayscale SSIM with data_range=255 and RGB
MAE on a 0--255 scale. OCR/CLIP and image-level scoring require materials and
dependencies outside this numerical package. Opaque source hashes preserve
provenance without including private paths or image content.
