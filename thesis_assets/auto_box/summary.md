# Pipeline Summary

**Input**: raw underwater image (coral + CoralWatch chart) → **Output**: coral bleaching severity

## Core Pipeline (4 Phases)

1. **Data Preparation** — index 100 images, extract chart reference colors (24 swatches)
2. **Image Processing** — detect chart → correct color → detect coral → extract ROI
3. **Measurement** — Hue branch (B/C/D/E from a*b*) + Score branch (1–6 from L* conditioned on hue)
4. **Evaluation** — coral-level accuracy + model-level metrics

## Key Numbers

| Metric | Value |
|--------|-------|
| Chart detection | `100/100` |
| Coral detection (Grounding DINO) | `100/100` |
| Coral detection (YOLO-World) | `100/100` |
| ΔE before correction | `21.28` |
| ΔE after correction | `7.37` |
| Seg mask used | `84–96%` of images |
| Bootstrap CI width | mean `0.003` (stable) |

## Expert Label Evaluation (20 images)

Expert labels available in `annotations/health_labels.csv` for 20 images with `hue_gt`, `score_gt`, `category_gt`.

Metrics to compute:
- Hue accuracy, Score accuracy (exact + ±1), Category accuracy
- Score MAE, Confusion matrices
- Per-backend comparison vs expert labels

## Surrogate Evaluation (100 images)

| Metric | Grounding DINO | YOLO-World |
|--------|---------------|------------|
| Perturbation success | `1.000` | `1.000` |
| Score std | `0.076` | `0.089` |
| Hue agreement | `0.967` | `0.968` |
| Monotonicity violation | `0.000` | `0.000` |

## Backend Comparison

| Metric | Value |
|--------|-------|
| Box IoU | `0.298` |
| Score abs diff | `0.528` |
| Hue agreement | `79%` |
| Category agreement | `56%` |

## Generated Assets

- `methodology_pipeline.html` — interactive pipeline diagram
- `coverage_waterfall.png`, `backend_dashboard.png`
- `roi_box_examples.png`, `robustness_violins.png`, `box_composition_views.png`
- `chart_detection_source_breakdown.png`, `chart_confidence_and_deltae.png`
- `coral_detector_source_breakdown.png`, `pipeline_overview.png`

Implementation details: see `methodology_details.md`
