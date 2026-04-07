# Methodology: Automated Coral Bleaching Severity Estimation

## Phase 1: Data Preparation

### 1.1 Dataset

- `100` underwater images (`4000 × 3000` px, JPG, Olympus TG-5)
- Every image contains a **CoralWatch Coral Health Chart** placed near the target coral colony
- No two images share the same colony; no adjacent continuous frames

### 1.2 Chart Reference

- Extract canonical `CIELAB` color values for all `24` CoralWatch swatches (`B1`–`E6`: 4 hue groups × 6 score levels)
- This reference table serves two roles:
  1. **Color correction**: target colors for calibrating underwater color distortion
  2. **Measurement**: hue centroids (`a*b*`) and per-hue lightness references (`L*`) for scoring

---

## Phase 2: Automated Image Processing Pipeline

### 2.1 Chart Detection

Locate the CoralWatch chart in the raw image to obtain its four corner coordinates.

- **Method**: local feature matching (`SIFT`/`ORB`) between the image and chart templates → `RANSAC` homography estimation → project chart corners into image coordinates
- **Geometric validation**: convexity, minimum area, minimum edge length
- **Result**: `100/100` images detected successfully

### 2.2 Color Correction

Use the detected chart as a known color reference to correct underwater color distortion across the entire image.

- **Rectify** the chart region to a canonical square via homography
- **Sample** each of the `24` swatch patches; keep only swatches with `≥ 60%` visible area
- **Fit** a least-squares linear RGB transform mapping observed swatch colors to reference colors
- **Reject** outlier swatches whose residual `ΔE` (CIEDE2000) exceeds a data-driven threshold, then **refit**
- **Apply** the corrected transform to the full image
- **Quality**: mean `ΔE` drops from `~21` (raw) to `~7` (corrected)

### 2.3 Coral Detection

Locate the target coral colony in the color-corrected image.

- **Method**: open-vocabulary object detection — `Grounding DINO` (text-guided) or `YOLO-World` (open-vocabulary YOLO)
- **Target selection**: reject boxes overlapping the chart `> 10%`; select the box nearest to the chart center (the chart is intentionally placed near the target colony)
- **Result**: `100/100` images detected per backend

### 2.4 ROI Extraction

Extract and filter the coral pixels for measurement.

1. **Shrink** the detection box by `×0.80` around its center → inner ROI (suppresses boundary noise)
2. **Exclude** chart pixels falling inside the ROI
3. **Apply segmentation mask** (if available) to keep only coral tissue pixels, excluding water, substrate, and algae
4. **Convert** remaining pixels to `CIELAB` color space
5. **Winsorize** each channel to suppress extreme outlier pixels

---

## Phase 3: Coral Bleaching Severity Measurement

The core contribution — measure coral color and map it to the CoralWatch scoring system.

### 3.1 Hue Branch (B / C / D / E)

Determine which CoralWatch hue group the coral belongs to, using chromaticity.

- Use only the `a*` and `b*` channels of the coral pixels
- Compute Euclidean distance from each pixel to the hue centroids `B`, `C`, `D`, `E` (derived from the chart reference)
- Assign each pixel to its nearest centroid
- **Output**:
  - `pred_hue` — dominant hue group (highest pixel proportion)
  - `hue_pct_b`, `hue_pct_c`, `hue_pct_d`, `hue_pct_e` — composition percentages

### 3.2 Score Branch (1–6)

Estimate the bleaching severity score using lightness, **conditioned on the hue determined in 3.1**.

- Use only the `L*` channel of the coral pixels
- Retrieve `L*` references **for the specific hue** determined in Section 3.1
  - Example: if `pred_hue = D`, compare against `D1, D2, D3, D4, D5, D6` lightness values
  - This is hue-conditional: each hue column on the CoralWatch chart has a different lightness gradient
- Compute `median(L*)` of the coral pixels → interpolate between the two nearest score references
- **Output**:
  - `pred_score` — continuous score (`1.0`–`6.0`)
  - `pred_bleaching_severity` — `7 − pred_score` (higher = more bleached)
  - `score_pct_1` ... `score_pct_6` — pixel-level score composition

### 3.3 Final Prediction

- `pred_category = pred_hue + round(pred_score)` → e.g., **D5**
- **Uncertainty quantification**:
  - Bootstrap `95%` CI (200 resamples) for the score estimate
  - Shannon entropy over hue and score distributions (low = confident, high = ambiguous)
  - Composite confidence combining chart quality, detector confidence, color correction quality, and pixel homogeneity

---

## Phase 4: Evaluation

### 4.1 Coral-Level Evaluation

Evaluate how well the system predicts coral bleaching severity.

**Accuracy vs Expert Labels** (`20` images with expert-annotated hue, score, and category in `health_labels.csv`):

| Metric | Description |
|--------|-------------|
| Hue accuracy | `pred_hue == hue_gt` |
| Score accuracy (exact) | `pred_score_rounded == score_gt` |
| Score accuracy (±1) | `|pred_score_rounded − score_gt| ≤ 1` |
| Category accuracy | `pred_category == category_gt` |
| Score MAE | `|pred_score_continuous − score_gt|` |
| Confusion matrix | Hue (4×4) and Score (6×6) |

**Surrogate metrics** (all 100 images, no labels needed):

| Metric | Description |
|--------|-------------|
| Monotonicity | Synthetic bleaching → severity must increase |
| Perturbation robustness | Small jitter → score and hue must stay stable |
| Backend agreement | Two independent detectors → similar measurements |

### 4.2 Model-Level Evaluation

Evaluate the engineering components of the pipeline.

| Metric | Description |
|--------|-------------|
| Chart detection rate | Successful chart localizations / 100 |
| Coral detection rate | Successful coral detections / 100 per backend |
| Full pipeline coverage | End-to-end success / 100 |
| Color correction quality | Mean ΔE before vs after correction |
| Runtime | Seconds per image per backend |
| YOLO detector metrics | mAP, precision, recall from training logs |
