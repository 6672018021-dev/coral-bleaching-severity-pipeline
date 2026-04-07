# Implementation Details

> Engineering details that support the core methodology but are not essential for understanding the system.
> Refer to `two_branch_methodology.md` for the core 4-phase methodology.

---

## Chart Detection: Tiered Template Search

Rather than testing all 13 chart templates exhaustively, templates are organized into three priority tiers:

| Tier | Templates | When used |
|------|-----------|-----------|
| 1 | `full` chart | Covers ~75% of images |
| 2 | `left_half`, `right_half`, `top_half`, `bottom_half` | For partially cropped charts |
| 3 | Quadrants and strips | For heavily occluded charts |

**Early exit**: When a candidate achieves `inliers ≥ 80` and `inliers/matches ≥ 0.6`, the search stops immediately without testing remaining tiers.

**Image features caching**: SIFT/ORB features are computed once per image per method and reused across all templates.

---

## Chart Detection: Learned Fallback

When feature matching fails all tiers, a trained `YOLO11n` chart detector provides a coarse bounding box. The box is expanded by `×1.25`, cropped, and feature matching retries within the crop. This hybrid preserves homography precision while improving recall.

- Training data: pseudo-labels from successful feature matching + manual verified corners
- Architecture: `YOLO11n`, `80` epochs, batch `4`, image size `960`
- CLI: `train_chart_box_detector`

---

## Coral Detection: Learned Fallback

When open-vocabulary detectors miss a coral, a trained `YOLO11n` coral detector provides a fallback. It was trained on pseudo-labels from both Grounding DINO and YOLO-World:

- Both backends agree (`IoU ≥ 0.15`): average the two boxes
- No overlap: prefer YOLO-World box
- Only one backend succeeded: use that box

Training uses color-corrected images. Architecture: `YOLO11n`, `100` epochs, batch `4`, image size `1280`. CLI: `train_coral_box_detector`.

---

## Coral Detection: Ensemble Backend

An optional third backend that runs both detectors simultaneously and merges their outputs:

- **Intersection-union merging**: Box pairs with `IoU ≥ 0.3` → spatial intersection box (`agreed = True`); unmatched boxes pass through (`agreed = False`)
- **Multi-criterion selection**: `0.3 × confidence + 0.2 × area_ratio + 0.2 × (1 − chart_overlap) + 0.3 × agreed`
- CLI: `run_auto_box_pipeline --backend ensemble`

---

## Color Correction: Adaptive ΔE Threshold

The outlier rejection threshold adapts to the image's correction quality:

```
adaptive_limit = min(IQR × 2 + median(residuals), 12.0)
effective_threshold = min(configured_18.0, adaptive_limit)
```

Images with good correction quality automatically receive stricter outlier thresholds.

---

## ROI: YOLO Segmentation Mask

A YOLO segmentation model produces a binary coral-vs-background mask. The mask is intersected with the inner ROI to exclude non-coral pixels (water, substrate, algae).

- Trained from manual masks in `annotations/verified_masks/` (legacy workflow)
- CLI: `train_yolo_seg`
- Applied in `84–96%` of images (depending on backend)

---

## Measurement: Adaptive Winsorization

Per-channel percentile clipping adapts to the interquartile range:

| Channel IQR | Clip percentiles | Rationale |
|-------------|-----------------|-----------|
| `< 5` | `5–95%` | Uniform pixels → outliers are obvious |
| `5–20` | `2–98%` | Normal range |
| `> 20` | `10–90%` | High spread → aggressive clipping |

---

## Pseudo-Label Bootstrapping Loop

The full execution order requires running the pipeline twice:

1. **Seed pass**: Run with pretrained models only → generate pseudo-labels
2. **Train**: Train chart/coral fallback detectors from pseudo-labels
3. **Refined pass**: Re-run with all models available

```bash
# Phase 1
python3 -m laroc_chart.cli.bootstrap
python3 -m laroc_chart.cli.build_chart_reference

# Phase 2 seed pass
python3 -m laroc_chart.cli.detect_chart_auto
python3 -m laroc_chart.cli.run_auto_box_pipeline --backend grounding_dino
python3 -m laroc_chart.cli.run_auto_box_pipeline --backend yolo_world

# Training
python3 -m laroc_chart.cli.train_chart_box_detector
python3 -m laroc_chart.cli.train_coral_box_detector

# Phase 2 refined pass
python3 -m laroc_chart.cli.detect_chart_auto
python3 -m laroc_chart.cli.run_auto_box_pipeline --backend grounding_dino
python3 -m laroc_chart.cli.run_auto_box_pipeline --backend yolo_world
python3 -m laroc_chart.cli.run_auto_box_pipeline --backend ensemble

# Phase 4
python3 -m laroc_chart.cli.evaluate_auto_box_pipeline
python3 -m laroc_chart.cli.generate_auto_box_assets
```
