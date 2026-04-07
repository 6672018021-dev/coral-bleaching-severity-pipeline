"""Evaluation helpers for the fully automatic box-based pipeline without human health GT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from skimage.color import lab2rgb, rgb2lab

from .auto_box import box_iou, extract_roi_lab_pixels, measure_lab_pixels
from .auto_box_pipeline import measure_with_fixed_roi
from .color_correction import apply_color_transform, compute_color_transform_from_image_rgb, load_image_rgb

HUE_PCT_COLUMNS = [f"hue_pct_{hue}" for hue in ("b", "c", "d", "e")]
SCORE_PCT_COLUMNS = [f"score_pct_{score}" for score in range(1, 7)]


def _lookup(row: pd.Series | dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in row and pd.notna(row[key]):
            return row[key]
    return default


def _measurement_kwargs(shared_cfg: dict[str, Any]) -> dict[str, int]:
    return {
        "max_measurement_pixels": int(shared_cfg.get("measurement_max_pixels", 200000)),
        "bootstrap_iterations": int(shared_cfg.get("bootstrap_iterations", 64)),
        "bootstrap_max_pixels": int(shared_cfg.get("bootstrap_max_pixels", 20000)),
        "random_seed": int(shared_cfg.get("measurement_random_seed", 42)),
    }


def load_corrected_rgb(corrected_dir: Path, image_id: str) -> np.ndarray:
    image = cv2.imread(str(corrected_dir / f"{image_id}.png"), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Missing corrected image for {image_id}.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def prediction_chart_polygon(row: pd.Series | dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            [float(_lookup(row, "chart_x_tl", "x_tl")), float(_lookup(row, "chart_y_tl", "y_tl"))],
            [float(_lookup(row, "chart_x_tr", "x_tr")), float(_lookup(row, "chart_y_tr", "y_tr"))],
            [float(_lookup(row, "chart_x_br", "x_br")), float(_lookup(row, "chart_y_br", "y_br"))],
            [float(_lookup(row, "chart_x_bl", "x_bl")), float(_lookup(row, "chart_y_bl", "y_bl"))],
        ],
        dtype=np.float32,
    )


def prediction_inner_roi(row: pd.Series | dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        int(round(float(row["inner_roi_x1"]))),
        int(round(float(row["inner_roi_y1"]))),
        int(round(float(row["inner_roi_x2"]))),
        int(round(float(row["inner_roi_y2"]))),
    )


def prediction_selected_box(row: pd.Series | dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(row["selected_box_x1"]),
        float(row["selected_box_y1"]),
        float(row["selected_box_x2"]),
        float(row["selected_box_y2"]),
    )


def jitter_chart_row(base_row: pd.Series | dict[str, Any], jitter_px: float) -> dict[str, Any]:
    offsets = np.array([[jitter_px, jitter_px], [-jitter_px, jitter_px], [-jitter_px, -jitter_px], [jitter_px, -jitter_px]], dtype=np.float32)
    polygon = prediction_chart_polygon(base_row) + offsets
    return {
        "x_tl": float(polygon[0, 0]),
        "y_tl": float(polygon[0, 1]),
        "x_tr": float(polygon[1, 0]),
        "y_tr": float(polygon[1, 1]),
        "x_br": float(polygon[2, 0]),
        "y_br": float(polygon[2, 1]),
        "x_bl": float(polygon[3, 0]),
        "y_bl": float(polygon[3, 1]),
        "inliers": _lookup(base_row, "chart_inliers", "inliers", default=0),
        "matches": _lookup(base_row, "chart_matches", "matches", default=0),
    }


def jitter_roi_box(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
    shift_ratio: float,
    scale_ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    cx = (x1 + x2) / 2.0 + (shift_ratio * width)
    cy = (y1 + y2) / 2.0 - (shift_ratio * height)
    new_width = width * (1.0 + scale_ratio)
    new_height = height * (1.0 + scale_ratio)
    nx1 = max(0, int(round(cx - new_width / 2.0)))
    ny1 = max(0, int(round(cy - new_height / 2.0)))
    nx2 = min(image_width, int(round(cx + new_width / 2.0)))
    ny2 = min(image_height, int(round(cy + new_height / 2.0)))
    nx2 = max(nx2, nx1 + 1)
    ny2 = max(ny2, ny1 + 1)
    return nx1, ny1, nx2, ny2


def perturb_brightness(image_rgb: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(image_rgb * (1.0 + delta), 0.0, 1.0)


def perturb_saturation(image_rgb: np.ndarray, scale: float) -> np.ndarray:
    hsv = cv2.cvtColor((image_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * scale, 0.0, 255.0)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return rgb.astype(np.float32) / 255.0


def perturb_blur(image_rgb: np.ndarray, sigma: float) -> np.ndarray:
    blurred = cv2.GaussianBlur((image_rgb * 255).astype(np.uint8), (0, 0), sigmaX=sigma, sigmaY=sigma)
    return blurred.astype(np.float32) / 255.0


def apply_synthetic_bleaching(roi_rgb: np.ndarray, l_shift: float, chroma_scale: float) -> np.ndarray:
    lab = rgb2lab(roi_rgb)
    lab[:, :, 0] = np.clip(lab[:, :, 0] + l_shift, 0.0, 100.0)
    lab[:, :, 1] *= chroma_scale
    lab[:, :, 2] *= chroma_scale
    return np.clip(lab2rgb(lab), 0.0, 1.0)


def measure_with_local_roi(
    roi_rgb: np.ndarray,
    chart_polygon: np.ndarray,
    roi_box: tuple[int, int, int, int],
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
) -> dict[str, Any] | None:
    roi_height, roi_width = roi_rgb.shape[:2]
    local_chart = chart_polygon.copy()
    local_chart[:, 0] -= float(roi_box[0])
    local_chart[:, 1] -= float(roi_box[1])
    try:
        coral_lab_pixels, roi_stats = extract_roi_lab_pixels(roi_rgb, (0, 0, roi_width, roi_height), local_chart)
    except ValueError:
        return None
    if len(coral_lab_pixels) < int(shared_cfg["min_analysis_pixels"]):
        return None
    measurement = measure_lab_pixels(
        coral_lab_pixels,
        swatch_table=swatch_table,
        winsorize_low_pct=float(shared_cfg["winsorize_low_pct"]),
        winsorize_high_pct=float(shared_cfg["winsorize_high_pct"]),
        **_measurement_kwargs(shared_cfg),
    )
    return {**roi_stats, **measurement}


def summarize_coverage(auto_chart_df: pd.DataFrame, prediction_df: pd.DataFrame, backend: str) -> dict[str, Any]:
    total_images = int(len(auto_chart_df))
    chart_success = int((auto_chart_df["status"] == "chart_detected").sum())
    backend_df = prediction_df[prediction_df["backend"] == backend].copy()
    coral_detected = int(backend_df["status"].isin(["success", "analysis_failed"]).sum())
    full_success = int((backend_df["status"] == "success").sum())
    return {
        "backend": backend,
        "total_images": total_images,
        "chart_detected_count": chart_success,
        "chart_detected_rate": float(chart_success / total_images) if total_images else 0.0,
        "coral_detected_count": coral_detected,
        "coral_detected_rate": float(coral_detected / total_images) if total_images else 0.0,
        "full_pipeline_success_count": full_success,
        "full_pipeline_success_rate": float(full_success / total_images) if total_images else 0.0,
        "mean_runtime_seconds": float(backend_df["runtime_seconds"].fillna(0).mean()) if not backend_df.empty else 0.0,
        "mean_detector_runtime_seconds": float(backend_df["detector_runtime_seconds"].fillna(0).mean()) if not backend_df.empty else 0.0,
    }


def evaluate_repeatability(
    prediction_df: pd.DataFrame,
    image_index: pd.DataFrame,
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
    eval_cfg: dict,
    corrected_dir: Path,
    progress_label: str | None = None,
    image_cache: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    image_lookup = image_index.set_index("image_id")
    perturbation_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    success_df = prediction_df[prediction_df["status"] == "success"].copy()
    total = len(success_df)
    for index, row in enumerate(success_df.itertuples(index=False), start=1):
        image_id = str(row.image_id)
        if image_cache is not None and image_id in image_cache:
            corrected_rgb = image_cache[image_id]["corrected"]
            raw_rgb = image_cache[image_id]["raw"]
        else:
            corrected_rgb = load_corrected_rgb(corrected_dir, image_id)
            image_row = image_lookup.loc[image_id]
            raw_rgb = load_image_rgb(image_row["file_path"])
        chart_polygon = prediction_chart_polygon(row._asdict())
        base_roi = prediction_inner_roi(row._asdict())
        base_box = prediction_selected_box(row._asdict())
        image_row = image_lookup.loc[image_id]
        x1, y1, x2, y2 = base_roi
        base_roi_rgb = corrected_rgb[y1:y2, x1:x2]
        base_raw_roi_rgb = raw_rgb[y1:y2, x1:x2]
        perturbations: list[tuple[str, str, np.ndarray | None, np.ndarray | None, tuple[int, int, int, int]]] = []

        jittered_chart_row = jitter_chart_row(row._asdict(), float(eval_cfg["chart_corner_jitter_px"]))
        jittered_transform, _, _ = compute_color_transform_from_image_rgb(
            image_rgb=raw_rgb,
            corners_row=pd.Series(jittered_chart_row),
            swatch_table=swatch_table,
            canonical_size=int(shared_cfg["canonical_size"]),
            min_visible_fraction=float(shared_cfg.get("swatch_min_visible_fraction", 0.60)),
            min_visible_swatches=int(shared_cfg.get("color_min_visible_swatches", 4)),
            nonblack_threshold=float(shared_cfg.get("swatch_nonblack_threshold", 0.02)),
            delta_e_outlier_threshold=float(shared_cfg.get("color_outlier_delta_e", 18.0)),
            image_id=image_id,
        )
        jittered_roi_rgb = apply_color_transform(base_raw_roi_rgb, jittered_transform)
        perturbations.append(("chart_jitter", "local", jittered_roi_rgb, prediction_chart_polygon(jittered_chart_row), base_roi))
        perturbations.append(("roi_jitter", "full", corrected_rgb, chart_polygon, jitter_roi_box(base_box, corrected_rgb.shape[1], corrected_rgb.shape[0], float(eval_cfg["roi_shift_ratio"]), float(eval_cfg["roi_scale_ratio"]))))
        perturbations.append(("brightness_plus", "local", perturb_brightness(base_roi_rgb, float(eval_cfg["brightness_delta"])), chart_polygon, base_roi))
        perturbations.append(("brightness_minus", "local", perturb_brightness(base_roi_rgb, -float(eval_cfg["brightness_delta"])), chart_polygon, base_roi))
        perturbations.append(("saturation_minus", "local", perturb_saturation(base_roi_rgb, float(eval_cfg["saturation_scale"])), chart_polygon, base_roi))
        perturbations.append(("blur", "local", perturb_blur(base_roi_rgb, float(eval_cfg["blur_sigma"])), chart_polygon, base_roi))

        records: list[dict[str, Any]] = []
        for perturbation_name, perturbation_mode, perturbed_rgb, perturbed_chart, roi_box in perturbations:
            if perturbation_mode == "local":
                measurement = measure_with_local_roi(perturbed_rgb, perturbed_chart, roi_box, swatch_table, shared_cfg)
            else:
                measurement = measure_with_fixed_roi(perturbed_rgb, perturbed_chart, roi_box, swatch_table, shared_cfg)
            record = {
                "backend": row.backend,
                "image_id": image_id,
                "perturbation": perturbation_name,
                "status": "success" if measurement is not None else "failed",
            }
            if measurement is not None:
                record.update(measurement)
            perturbation_rows.append(record)
            records.append(record)

        success_records = [record for record in records if record["status"] == "success"]
        if not success_records:
            summary_rows.append(
                {
                    "backend": row.backend,
                    "image_id": image_id,
                    "perturbation_success_rate": 0.0,
                    "score_std": np.nan,
                    "severity_std": np.nan,
                    "hue_agreement_rate": 0.0,
                    "hue_pct_mae": np.nan,
                    "score_pct_mae": np.nan,
                }
            )
            continue

        perturb_df = pd.DataFrame(success_records)
        base_score = float(row.pred_score_continuous)
        base_severity = float(row.pred_bleaching_severity_continuous)
        base_hue = str(row.pred_hue)
        base_hue_pct = np.array([float(getattr(row, column)) for column in HUE_PCT_COLUMNS], dtype=float)
        base_score_pct = np.array([float(getattr(row, column)) for column in SCORE_PCT_COLUMNS], dtype=float)
        hue_pct_mae = []
        score_pct_mae = []
        for record in success_records:
            hue_pct_mae.append(float(np.abs(np.array([record[column] for column in HUE_PCT_COLUMNS], dtype=float) - base_hue_pct).mean()))
            score_pct_mae.append(float(np.abs(np.array([record[column] for column in SCORE_PCT_COLUMNS], dtype=float) - base_score_pct).mean()))
        summary_rows.append(
            {
                "backend": row.backend,
                "image_id": image_id,
                "perturbation_success_rate": float(len(success_records) / len(records)),
                "score_std": float(np.std([base_score] + perturb_df["pred_score_continuous"].tolist(), ddof=0)),
                "severity_std": float(np.std([base_severity] + perturb_df["pred_bleaching_severity_continuous"].tolist(), ddof=0)),
                "hue_agreement_rate": float((perturb_df["pred_hue"].astype(str) == base_hue).mean()),
                "hue_pct_mae": float(np.mean(hue_pct_mae)),
                "score_pct_mae": float(np.mean(score_pct_mae)),
            }
        )
        if progress_label and (index % 5 == 0 or index == total):
            print(f"{progress_label}: repeatability {index}/{total}")
    return pd.DataFrame(perturbation_rows), pd.DataFrame(summary_rows)


def evaluate_monotonicity(
    prediction_df: pd.DataFrame,
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
    eval_cfg: dict,
    corrected_dir: Path,
    progress_label: str | None = None,
    image_cache: dict[str, dict[str, np.ndarray]] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    levels = list(eval_cfg["synthetic_bleaching_levels"])
    success_df = prediction_df[prediction_df["status"] == "success"].copy()
    total = len(success_df)
    for index, row in enumerate(success_df.itertuples(index=False), start=1):
        image_id = str(row.image_id)
        if image_cache is not None and image_id in image_cache:
            corrected_rgb = image_cache[image_id]["corrected"]
        else:
            corrected_rgb = load_corrected_rgb(corrected_dir, image_id)
        chart_polygon = prediction_chart_polygon(row._asdict())
        base_roi = prediction_inner_roi(row._asdict())
        x1, y1, x2, y2 = base_roi
        base_roi_rgb = corrected_rgb[y1:y2, x1:x2]
        severities = [float(row.pred_bleaching_severity_continuous)]
        record: dict[str, Any] = {
            "backend": row.backend,
            "image_id": row.image_id,
            "severity_base": float(row.pred_bleaching_severity_continuous),
        }
        monotonic_ok = True
        for level in levels:
            modified_roi = apply_synthetic_bleaching(base_roi_rgb, float(level["l_shift"]), float(level["chroma_scale"]))
            measurement = measure_with_local_roi(modified_roi, chart_polygon, base_roi, swatch_table, shared_cfg)
            if measurement is None:
                monotonic_ok = False
                record[f"severity_{level['name']}"] = np.nan
                continue
            severity = float(measurement["pred_bleaching_severity_continuous"])
            record[f"severity_{level['name']}"] = severity
            severities.append(severity)
        valid = [value for value in severities if not np.isnan(value)]
        for previous, current in zip(valid, valid[1:], strict=False):
            if current + 1e-6 < previous:
                monotonic_ok = False
                break
        record["monotonic_ok"] = int(monotonic_ok)
        rows.append(record)
        if progress_label and (index % 5 == 0 or index == total):
            print(f"{progress_label}: monotonicity {index}/{total}")
    return pd.DataFrame(rows)


def summarize_robustness(summary_df: pd.DataFrame, monotonicity_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for backend in sorted(summary_df["backend"].dropna().unique()):
        backend_summary = summary_df[summary_df["backend"] == backend]
        backend_mono = monotonicity_df[monotonicity_df["backend"] == backend]
        row = {
            "backend": backend,
            "mean_perturbation_success_rate": float(backend_summary["perturbation_success_rate"].mean()) if not backend_summary.empty else 0.0,
            "mean_score_std": float(backend_summary["score_std"].mean()) if not backend_summary.empty else np.nan,
            "mean_severity_std": float(backend_summary["severity_std"].mean()) if not backend_summary.empty else np.nan,
            "mean_hue_agreement_rate": float(backend_summary["hue_agreement_rate"].mean()) if not backend_summary.empty else np.nan,
            "mean_hue_pct_mae": float(backend_summary["hue_pct_mae"].mean()) if not backend_summary.empty else np.nan,
            "mean_score_pct_mae": float(backend_summary["score_pct_mae"].mean()) if not backend_summary.empty else np.nan,
            "monotonicity_violation_rate": float(1.0 - backend_mono["monotonic_ok"].mean()) if not backend_mono.empty else np.nan,
        }
        for column in [col for col in backend_mono.columns if col.startswith("severity_")]:
            row[f"dataset_mean_{column}"] = float(backend_mono[column].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def compare_backends(grounding_df: pd.DataFrame, yolo_df: pd.DataFrame) -> pd.DataFrame:
    ground = grounding_df[grounding_df["status"] == "success"].copy()
    yolo = yolo_df[yolo_df["status"] == "success"].copy()
    merged = ground.merge(yolo, on="image_id", suffixes=("_grounding_dino", "_yolo_world"))
    if merged.empty:
        return pd.DataFrame(
            [
                {
                    "shared_success_count": 0,
                    "box_iou_mean": np.nan,
                    "score_abs_diff_mean": np.nan,
                    "severity_abs_diff_mean": np.nan,
                    "hue_agreement_rate": np.nan,
                    "category_agreement_rate": np.nan,
                    "hue_pct_mae": np.nan,
                    "score_pct_mae": np.nan,
                    "runtime_ratio_grounding_over_yolo": np.nan,
                }
            ]
        )
    box_ious = [
        box_iou(
            (
                row.selected_box_x1_grounding_dino,
                row.selected_box_y1_grounding_dino,
                row.selected_box_x2_grounding_dino,
                row.selected_box_y2_grounding_dino,
            ),
            (
                row.selected_box_x1_yolo_world,
                row.selected_box_y1_yolo_world,
                row.selected_box_x2_yolo_world,
                row.selected_box_y2_yolo_world,
            ),
        )
        for row in merged.itertuples(index=False)
    ]
    hue_pct_mae = []
    score_pct_mae = []
    for row in merged.itertuples(index=False):
        hue_ground = np.array([getattr(row, f"{column}_grounding_dino") for column in HUE_PCT_COLUMNS], dtype=float)
        hue_yolo = np.array([getattr(row, f"{column}_yolo_world") for column in HUE_PCT_COLUMNS], dtype=float)
        score_ground = np.array([getattr(row, f"{column}_grounding_dino") for column in SCORE_PCT_COLUMNS], dtype=float)
        score_yolo = np.array([getattr(row, f"{column}_yolo_world") for column in SCORE_PCT_COLUMNS], dtype=float)
        hue_pct_mae.append(float(np.abs(hue_ground - hue_yolo).mean()))
        score_pct_mae.append(float(np.abs(score_ground - score_yolo).mean()))
    return pd.DataFrame(
        [
            {
                "shared_success_count": int(len(merged)),
                "box_iou_mean": float(np.mean(box_ious)),
                "score_abs_diff_mean": float(np.abs(merged["pred_score_continuous_grounding_dino"] - merged["pred_score_continuous_yolo_world"]).mean()),
                "severity_abs_diff_mean": float(np.abs(merged["pred_bleaching_severity_continuous_grounding_dino"] - merged["pred_bleaching_severity_continuous_yolo_world"]).mean()),
                "hue_agreement_rate": float((merged["pred_hue_grounding_dino"].astype(str) == merged["pred_hue_yolo_world"].astype(str)).mean()),
                "category_agreement_rate": float((merged["pred_category_grounding_dino"].astype(str) == merged["pred_category_yolo_world"].astype(str)).mean()),
                "hue_pct_mae": float(np.mean(hue_pct_mae)),
                "score_pct_mae": float(np.mean(score_pct_mae)),
                "runtime_ratio_grounding_over_yolo": float(merged["runtime_seconds_grounding_dino"].mean() / max(merged["runtime_seconds_yolo_world"].mean(), 1e-6)),
            }
        ]
    )
