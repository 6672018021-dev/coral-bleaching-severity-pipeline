"""Helpers for the fully automatic box-based coral pipeline."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from .auto_box import (
    BoxSelection,
    box_chart_overlap_ratio,
    chart_polygon_from_row,
    chart_status,
    extract_roi_lab_pixels,
    measure_lab_pixels,
    polygon_center,
    select_target_box,
    shrink_box,
)
from .color_correction import load_image_rgb, process_color_correction
from .ensemble import ensemble_detections, select_target_box_ensemble
from .open_vocab_detectors import DetectionCandidate
from .yolo_support import predict_mask_from_array


def _measurement_kwargs(shared_cfg: dict[str, Any]) -> dict[str, int]:
    return {
        "max_measurement_pixels": int(shared_cfg.get("measurement_max_pixels", 200000)),
        "bootstrap_iterations": int(shared_cfg.get("bootstrap_iterations", 64)),
        "bootstrap_max_pixels": int(shared_cfg.get("bootstrap_max_pixels", 20000)),
        "random_seed": int(shared_cfg.get("measurement_random_seed", 42)),
    }


def _float_tuple(shared_cfg: dict[str, Any], key: str, default: tuple[float, ...]) -> tuple[float, ...]:
    values = shared_cfg.get(key)
    if values is None:
        return default
    if isinstance(values, (list, tuple)):
        return tuple(float(value) for value in values)
    return (float(values),)


def _color_correction_cache_key(
    image_row: pd.Series | dict[str, Any],
    chart_row: pd.Series | dict[str, Any],
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
) -> dict[str, Any]:
    image_path = Path(str(image_row["file_path"]))
    stat = image_path.stat()
    swatch_columns = [column for column in ["swatch_id", "r", "g", "b", "lab_l", "lab_a", "lab_b"] if column in swatch_table.columns]
    swatch_payload = swatch_table[swatch_columns].round(6).to_csv(index=False)
    return {
        "cache_version": 5,
        "image_path": str(image_path.resolve()),
        "image_mtime_ns": int(stat.st_mtime_ns),
        "chart_corners": {
            key: round(float(chart_row[key]), 4)
            for key in ["x_tl", "y_tl", "x_tr", "y_tr", "x_br", "y_br", "x_bl", "y_bl"]
        },
        "correction_params": {
            "canonical_size": int(shared_cfg["canonical_size"]),
            "swatch_min_visible_fraction": float(shared_cfg.get("swatch_min_visible_fraction", 0.60)),
            "color_min_visible_swatches": int(shared_cfg.get("color_min_visible_swatches", 4)),
            "swatch_nonblack_threshold": float(shared_cfg.get("swatch_nonblack_threshold", 0.02)),
            "color_outlier_delta_e": float(shared_cfg.get("color_outlier_delta_e", 18.0)),
            "color_preview_max_dim": int(shared_cfg.get("color_preview_max_dim", 512)),
            "color_clip_penalty": float(shared_cfg.get("color_clip_penalty", 40.0)),
            "color_transform_blend_alphas": list(_float_tuple(shared_cfg, "color_transform_blend_alphas", (0.50, 0.75))),
            "color_luminance_preserve_alphas": list(_float_tuple(shared_cfg, "color_luminance_preserve_alphas", (0.75,))),
            "color_include_nearest_palette_candidate": bool(shared_cfg.get("color_include_nearest_palette_candidate", False)),
            "color_palette_chunk_size": int(shared_cfg.get("color_palette_chunk_size", 200000)),
        },
        "swatch_signature": hashlib.sha1(swatch_payload.encode("utf-8")).hexdigest(),
    }


def _load_cached_color_correction(
    corrected_path: Path,
    rectified_path: Path,
    metrics_path: Path,
    cache_key: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]] | None:
    if not (corrected_path.exists() and rectified_path.exists() and metrics_path.exists()):
        return None
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("cache_key") != cache_key:
        return None
    try:
        corrected_rgb = load_image_rgb(corrected_path)
    except ValueError:
        return None
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        return None
    return corrected_rgb, metrics


def _write_color_correction_cache(
    rectified_rgb: np.ndarray,
    corrected_rgb: np.ndarray,
    corrected_path: Path,
    rectified_path: Path,
    metrics_path: Path,
    cache_key: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    corrected_bgr = cv2.cvtColor((corrected_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    rectified_bgr = cv2.cvtColor((rectified_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(corrected_path), corrected_bgr)
    cv2.imwrite(str(rectified_path), rectified_bgr)
    metrics_path.write_text(
        json.dumps({"cache_key": cache_key, "metrics": metrics}, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def ensure_corrected_image(
    image_row: pd.Series | dict[str, Any],
    chart_row: pd.Series | dict[str, Any],
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
    corrected_dir: Path,
    rectified_dir: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    image_id = str(image_row["image_id"])
    corrected_path = corrected_dir / f"{image_id}.png"
    rectified_path = rectified_dir / f"{image_id}.png"
    metrics_path = corrected_dir / f"{image_id}.metrics.json"
    corrected_dir.mkdir(parents=True, exist_ok=True)
    rectified_dir.mkdir(parents=True, exist_ok=True)
    cache_key = _color_correction_cache_key(image_row, chart_row, swatch_table, shared_cfg)
    cached = _load_cached_color_correction(corrected_path, rectified_path, metrics_path, cache_key)
    if cached is not None:
        return cached

    corrected_rgb, rectified_rgb, metrics = process_color_correction(
        image_path=image_row["file_path"],
        corners_row=pd.Series(chart_row),
        swatch_table=swatch_table,
        canonical_size=int(shared_cfg["canonical_size"]),
        min_visible_fraction=float(shared_cfg.get("swatch_min_visible_fraction", 0.60)),
        min_visible_swatches=int(shared_cfg.get("color_min_visible_swatches", 4)),
        nonblack_threshold=float(shared_cfg.get("swatch_nonblack_threshold", 0.02)),
        delta_e_outlier_threshold=float(shared_cfg.get("color_outlier_delta_e", 18.0)),
        preview_max_dim=int(shared_cfg.get("color_preview_max_dim", 512)),
        clip_penalty=float(shared_cfg.get("color_clip_penalty", 40.0)),
        blend_alphas=_float_tuple(shared_cfg, "color_transform_blend_alphas", (0.50, 0.75)),
        luminance_preserve_alphas=_float_tuple(shared_cfg, "color_luminance_preserve_alphas", (0.75,)),
        include_nearest_palette_candidate=bool(shared_cfg.get("color_include_nearest_palette_candidate", False)),
        palette_chunk_size=int(shared_cfg.get("color_palette_chunk_size", 200000)),
    )
    _write_color_correction_cache(
        rectified_rgb=rectified_rgb,
        corrected_rgb=corrected_rgb,
        corrected_path=corrected_path,
        rectified_path=rectified_path,
        metrics_path=metrics_path,
        cache_key=cache_key,
        metrics=metrics,
    )
    return corrected_rgb, metrics


def _result_base(
    image_row: pd.Series | dict[str, Any],
    backend: str,
    chart_row: pd.Series | dict[str, Any],
    chart_cfg: dict,
) -> dict[str, Any]:
    status, chart_confidence = chart_status(
        chart_row,
        min_inliers=int(chart_cfg["chart_min_inliers"]),
        min_matches=int(chart_cfg["chart_min_matches"]),
    )
    chart_polygon = chart_polygon_from_row(chart_row)
    chart_center_x, chart_center_y = polygon_center(chart_polygon)
    return {
        "image_id": image_row["image_id"],
        "backend": backend,
        "status": status,
        "failure_status": "" if status == "chart_detected" else "chart_detection_failed",
        "chart_confidence": chart_confidence,
        "chart_inliers": float(chart_row.get("inliers", 0) or 0),
        "chart_matches": float(chart_row.get("matches", 0) or 0),
        "chart_center_x": chart_center_x,
        "chart_center_y": chart_center_y,
        "chart_x_tl": float(chart_polygon[0, 0]),
        "chart_y_tl": float(chart_polygon[0, 1]),
        "chart_x_tr": float(chart_polygon[1, 0]),
        "chart_y_tr": float(chart_polygon[1, 1]),
        "chart_x_br": float(chart_polygon[2, 0]),
        "chart_y_br": float(chart_polygon[2, 1]),
        "chart_x_bl": float(chart_polygon[3, 0]),
        "chart_y_bl": float(chart_polygon[3, 1]),
    }


def _extract_and_measure(
    result: dict[str, Any],
    selected: BoxSelection,
    detector_source: str,
    corrected_rgb: np.ndarray,
    correction_metrics: dict[str, Any],
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
    started: float,
    detect_seconds: float,
    seg_model_path: str | None = None,
    seg_conf: float = 0.01,
    seg_device: str = "cpu",
) -> dict[str, Any]:
    """Shared ROI extraction, measurement, and confidence logic."""
    image_height, image_width = corrected_rgb.shape[:2]
    chart_polygon = chart_polygon_from_row(
        {k.removeprefix("chart_"): result[k] for k in result if k.startswith("chart_x_") or k.startswith("chart_y_")}
    )

    inner_roi = shrink_box(
        selected.candidate,
        scale=float(shared_cfg["inner_roi_scale"]),
        image_width=image_width,
        image_height=image_height,
    )

    coral_seg_mask = None
    if seg_model_path is not None:
        try:
            image_uint8 = (corrected_rgb * 255).astype(np.uint8)
            corrected_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
            coral_seg_mask = predict_mask_from_array(
                seg_model_path, corrected_bgr, conf=seg_conf, device=seg_device,
            )
        except Exception:
            coral_seg_mask = None

    try:
        coral_lab_pixels, roi_stats = extract_roi_lab_pixels(
            corrected_rgb, inner_roi, chart_polygon, coral_seg_mask=coral_seg_mask,
        )
    except ValueError:
        result.update({
            "status": "analysis_failed",
            "failure_status": "analysis_failed",
            "runtime_seconds": detect_seconds,
            "detector_runtime_seconds": detect_seconds,
            **correction_metrics,
        })
        return result

    if len(coral_lab_pixels) < int(shared_cfg["min_analysis_pixels"]):
        result.update({
            "status": "analysis_failed",
            "failure_status": "analysis_failed",
            "runtime_seconds": detect_seconds,
            "detector_runtime_seconds": detect_seconds,
            **roi_stats,
            **correction_metrics,
        })
        return result

    measurement = measure_lab_pixels(
        coral_lab_pixels,
        swatch_table=swatch_table,
        winsorize_low_pct=float(shared_cfg["winsorize_low_pct"]),
        winsorize_high_pct=float(shared_cfg["winsorize_high_pct"]),
        **_measurement_kwargs(shared_cfg),
    )
    total_seconds = time.perf_counter() - started
    result.update({
        "status": "success",
        "failure_status": "",
        "detector_label": selected.candidate.label,
        "detector_source": detector_source,
        "detector_confidence": selected.candidate.confidence,
        "detector_runtime_seconds": detect_seconds,
        "runtime_seconds": total_seconds,
        "selected_box_x1": selected.candidate.x1,
        "selected_box_y1": selected.candidate.y1,
        "selected_box_x2": selected.candidate.x2,
        "selected_box_y2": selected.candidate.y2,
        "selected_box_area": selected.candidate.area,
        "selected_box_center_x": selected.candidate.center[0],
        "selected_box_center_y": selected.candidate.center[1],
        "selected_box_chart_overlap_ratio": selected.overlap_ratio,
        "selected_box_chart_distance": selected.distance_to_chart,
        "inner_roi_x1": inner_roi[0],
        "inner_roi_y1": inner_roi[1],
        "inner_roi_x2": inner_roi[2],
        "inner_roi_y2": inner_roi[3],
        **roi_stats,
        **measurement,
        **correction_metrics,
    })

    chart_conf = float(result.get("chart_confidence", 0.0))
    det_conf = float(selected.candidate.confidence)
    delta_e_after = float(correction_metrics.get("delta_e_mean_after", 15.0))
    color_quality = max(0.0, min(1.0, 1.0 - delta_e_after / 20.0))
    l_iqr = float(measurement.get("lightness_iqr", 15.0))
    pixel_homogeneity = max(0.0, min(1.0, 1.0 - l_iqr / 30.0))
    composite_confidence = 0.3 * chart_conf + 0.25 * det_conf + 0.25 * color_quality + 0.2 * pixel_homogeneity
    hue_entropy = float(measurement.get("hue_entropy", 1.0))
    if composite_confidence > 0.55 and hue_entropy < 0.8:
        reliability = "high"
    elif composite_confidence > 0.35:
        reliability = "medium"
    else:
        reliability = "low"
    result["composite_confidence"] = composite_confidence
    result["chart_conf_component"] = chart_conf
    result["detector_conf_component"] = det_conf
    result["color_quality_component"] = color_quality
    result["pixel_homogeneity_component"] = pixel_homogeneity
    result["reliability"] = reliability

    return result


def _fallback_candidate_from_prediction(fallback_prediction) -> DetectionCandidate:
    """Convert a YOLO box prediction to a DetectionCandidate."""
    return DetectionCandidate(
        label=fallback_prediction.label,
        confidence=fallback_prediction.confidence,
        x1=fallback_prediction.x1,
        y1=fallback_prediction.y1,
        x2=fallback_prediction.x2,
        y2=fallback_prediction.y2,
    )


def detect_and_measure_image(
    image_row: pd.Series | dict[str, Any],
    chart_row: pd.Series | dict[str, Any],
    corrected_rgb: np.ndarray,
    correction_metrics: dict[str, Any],
    detector,
    backend: str,
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
    fallback_box_detector=None,
    fallback_box_conf: float = 0.001,
    seg_model_path: str | None = None,
    seg_conf: float = 0.01,
    seg_device: str = "cpu",
) -> dict[str, Any]:
    result = _result_base(image_row, backend, chart_row, shared_cfg)
    if result["failure_status"]:
        result.update({"runtime_seconds": 0.0, **correction_metrics})
        return result

    chart_polygon = chart_polygon_from_row(chart_row)
    image_uint8 = (corrected_rgb * 255).astype(np.uint8)
    started = time.perf_counter()
    candidates = detector.detect(image_uint8)
    detector_source = backend
    detect_seconds = time.perf_counter() - started

    selected = select_target_box(
        candidates,
        chart_polygon=chart_polygon,
        max_chart_overlap_ratio=float(shared_cfg["max_chart_overlap_ratio"]),
    )
    if selected is None and fallback_box_detector is not None:
        fallback_prediction = fallback_box_detector.predict_best(image_uint8, conf=fallback_box_conf)
        if fallback_prediction is not None:
            fallback_candidate = _fallback_candidate_from_prediction(fallback_prediction)
            selected = select_target_box(
                [fallback_candidate],
                chart_polygon=chart_polygon,
                max_chart_overlap_ratio=float(shared_cfg["max_chart_overlap_ratio"]),
            )
            if selected is not None:
                detector_source = f"{backend}+coral_box_fallback"
            else:
                chart_center = polygon_center(chart_polygon)
                cx, cy = fallback_candidate.center
                selected = BoxSelection(
                    candidate=fallback_candidate,
                    overlap_ratio=box_chart_overlap_ratio(fallback_candidate, chart_polygon),
                    distance_to_chart=float(np.hypot(cx - chart_center[0], cy - chart_center[1])),
                )
                detector_source = f"{backend}+coral_box_force"

    if selected is None:
        result.update({
            "status": "coral_detection_failed",
            "failure_status": "coral_detection_failed",
            "runtime_seconds": detect_seconds,
            "detector_runtime_seconds": detect_seconds,
            **correction_metrics,
        })
        return result

    return _extract_and_measure(
        result, selected, detector_source, corrected_rgb, correction_metrics,
        swatch_table, shared_cfg, started, detect_seconds,
        seg_model_path=seg_model_path, seg_conf=seg_conf, seg_device=seg_device,
    )


def measure_with_fixed_roi(
    corrected_rgb: np.ndarray,
    chart_polygon: np.ndarray,
    roi_box: tuple[int, int, int, int],
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
) -> dict[str, Any] | None:
    try:
        coral_lab_pixels, roi_stats = extract_roi_lab_pixels(corrected_rgb, roi_box, chart_polygon)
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


def detect_and_measure_image_ensemble(
    image_row: pd.Series | dict[str, Any],
    chart_row: pd.Series | dict[str, Any],
    corrected_rgb: np.ndarray,
    correction_metrics: dict[str, Any],
    detector_a,
    detector_b,
    swatch_table: pd.DataFrame,
    shared_cfg: dict,
    fallback_box_detector=None,
    fallback_box_conf: float = 0.001,
    seg_model_path: str | None = None,
    seg_conf: float = 0.01,
    seg_device: str = "cpu",
    ensemble_iou_threshold: float = 0.3,
) -> dict[str, Any]:
    """Run both backends, merge detections, and measure the consensus box."""
    result = _result_base(image_row, "ensemble", chart_row, shared_cfg)
    if result["failure_status"]:
        result.update({"runtime_seconds": 0.0, **correction_metrics})
        return result

    image_height, image_width = corrected_rgb.shape[:2]
    chart_polygon = chart_polygon_from_row(chart_row)
    image_uint8 = (corrected_rgb * 255).astype(np.uint8)

    started = time.perf_counter()
    candidates_a = detector_a.detect(image_uint8)
    candidates_b = detector_b.detect(image_uint8)
    detect_seconds = time.perf_counter() - started

    merged = ensemble_detections(candidates_a, candidates_b, iou_threshold=ensemble_iou_threshold)
    image_area = float(image_width * image_height)
    selected = select_target_box_ensemble(
        merged,
        chart_polygon=chart_polygon,
        max_chart_overlap_ratio=float(shared_cfg["max_chart_overlap_ratio"]),
        image_area=image_area,
    )

    if selected is None and fallback_box_detector is not None:
        fallback_prediction = fallback_box_detector.predict_best(image_uint8, conf=fallback_box_conf)
        if fallback_prediction is not None:
            fallback_candidate = _fallback_candidate_from_prediction(fallback_prediction)
            chart_center = polygon_center(chart_polygon)
            cx, cy = fallback_candidate.center
            selected = BoxSelection(
                candidate=fallback_candidate,
                overlap_ratio=box_chart_overlap_ratio(fallback_candidate, chart_polygon),
                distance_to_chart=float(np.hypot(cx - chart_center[0], cy - chart_center[1])),
            )

    if selected is None:
        result.update({
            "status": "coral_detection_failed",
            "failure_status": "coral_detection_failed",
            "runtime_seconds": detect_seconds,
            "detector_runtime_seconds": detect_seconds,
            **correction_metrics,
        })
        return result

    return _extract_and_measure(
        result, selected, "ensemble", corrected_rgb, correction_metrics,
        swatch_table, shared_cfg, started, detect_seconds,
        seg_model_path=seg_model_path, seg_conf=seg_conf, seg_device=seg_device,
    )
