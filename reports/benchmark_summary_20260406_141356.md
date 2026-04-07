# Benchmark Summary

Timestamp: `2026-04-06 14:13:56 +07`

Scope:
- 100-image full reruns on the optimized pipeline
- `yolo_world` benchmarked on the optimized pipeline
- `grounding_dino` benchmarked twice: optimized `use_fast=True` and optimized `use_fast=False`
- `ensemble` benchmarked twice: optimized with Grounding DINO `use_fast=True` and `use_fast=False`
- Baseline comparisons are against the pre-optimization report files that existed before this benchmark round

Current report-file state after this round:
- [auto_box_predictions_yolo_world.csv](/Users/vebkks/Documents/laroc-chart/reports/auto_box_predictions_yolo_world.csv) reflects the optimized `yolo_world` run
- [auto_box_predictions_grounding_dino.csv](/Users/vebkks/Documents/laroc-chart/reports/auto_box_predictions_grounding_dino.csv) reflects the optimized `grounding_dino` run with `use_fast=False`
- [auto_box_predictions_ensemble.csv](/Users/vebkks/Documents/laroc-chart/reports/auto_box_predictions_ensemble.csv) reflects the optimized `ensemble` run with `use_fast=False`

## Main Results

| Backend | Variant | Mean Runtime (s) | P50 (s) | P90 (s) | Max (s) | Detector Mean (s) | Wall s / image | Speedup vs Baseline | Drift vs Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo_world | baseline | 6.266 | 6.218 | 10.713 | 13.610 | 0.875 | - | 1.00x | category 0, score 0, hue 0 |
| yolo_world | optimized | 1.324 | 1.309 | 1.531 | 2.778 | 0.784 | 1.596 | 4.73x | category 0, score 0, hue 0 |
| grounding_dino | baseline | 9.935 | 9.864 | 17.104 | 20.433 | 0.720 | - | 1.00x | baseline |
| grounding_dino | optimized_fast | 1.318 | 1.306 | 1.571 | 2.362 | 0.650 | 1.699 | 7.54x | category 5, score 1, hue 4 |
| grounding_dino | optimized_slow | 1.396 | 1.358 | 1.669 | 2.115 | 0.698 | 1.733 | 7.12x | category 6, score 1, hue 5 |
| ensemble | baseline | 9.276 | 8.913 | 13.871 | 22.722 | 1.766 | - | 1.00x | baseline |
| ensemble | optimized_fast | 2.147 | 2.067 | 2.648 | 3.931 | 1.504 | 2.507 | 4.32x | category 1, score 0, hue 1 |
| ensemble | optimized_slow | 2.032 | 2.002 | 2.276 | 3.278 | 1.455 | 2.377 | 4.57x | category 1, score 0, hue 1 |

## Key Takeaways

- `yolo_world` remains the most stable backend in this repo after optimization.
- `yolo_world` improved from `6.266s` to `1.324s` mean runtime and kept `category`, `score`, and `hue` identical on all 100 images.
- `grounding_dino` improved the most in raw speed, but it introduced small prediction drift relative to the baseline.
- Setting `use_fast=False` for `grounding_dino` did not improve stability on this dataset.
- For `grounding_dino`, `use_fast=False` was slightly slower than `use_fast=True` and drifted on one additional image.
- `ensemble` stayed robust in score and drifted on only one image in both `use_fast=True` and `use_fast=False`.
- `ensemble` was slightly faster with `use_fast=False` in this benchmark round.

## Prediction Drift Details

Optimized `grounding_dino` with `use_fast=True` changed these images relative to the baseline:
- `P8250073`: `D6 -> E6`
- `P8250092`: `E4 -> E5`
- `P8250104`: `E6 -> D6`
- `P8250114`: `E6 -> D6`
- `P8250193`: `E6 -> D6`

Optimized `grounding_dino` with `use_fast=False` changed these images relative to the baseline:
- `P8250037`: `B6 -> E6`
- `P8250073`: `D6 -> E6`
- `P8250092`: `E4 -> E5`
- `P8250104`: `E6 -> D6`
- `P8250114`: `E6 -> D6`
- `P8250193`: `E6 -> D6`

Optimized `ensemble` changed this image relative to the baseline in both processor modes:
- `P8250090`: `D6 -> E6`

## Files

- Structured benchmark table: [benchmark_summary_20260406_141356.csv](/Users/vebkks/Documents/laroc-chart/reports/benchmark_summary_20260406_141356.csv)
- Drift details: [benchmark_drift_20260406_141356.csv](/Users/vebkks/Documents/laroc-chart/reports/benchmark_drift_20260406_141356.csv)
