"""Shared box-based ROI logic for the fully automatic coral color-state pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd
from skimage.color import rgb2lab

from .constants import HUE_GROUPS, SCORE_LEVELS
from .direct_mapping import hue_ab_centroids, interpolate_score_from_lightness, score_lightness_references, score_lightness_references_by_hue
from .open_vocab_detectors import DetectionCandidate


@dataclass(frozen=True)
class BoxSelection:
    candidate: DetectionCandidate
    overlap_ratio: float
    distance_to_chart: float


def chart_polygon_from_row(row: pd.Series | dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            [float(row["x_tl"]), float(row["y_tl"])],
            [float(row["x_tr"]), float(row["y_tr"])],
            [float(row["x_br"]), float(row["y_br"])],
            [float(row["x_bl"]), float(row["y_bl"])],
        ],
        dtype=np.float32,
    )


def polygon_center(polygon: np.ndarray) -> tuple[float, float]:
    center = polygon.mean(axis=0)
    return float(center[0]), float(center[1])


def compute_chart_confidence(
    inliers: float,
    matches: float,
    threshold_inliers: float,
    threshold_matches: float,
) -> float:
    inlier_component = min(float(inliers) / (2.0 * float(threshold_inliers)), 1.0)
    match_component = min(float(matches) / (2.0 * float(threshold_matches)), 1.0)
    return float((inlier_component + match_component) / 2.0)


def chart_required_thresholds(record: dict[str, Any], min_inliers: int, min_matches: int) -> tuple[float, float]:
    template_fraction = float(record.get("template_fraction", 1.0) or 1.0)
    template_fraction = float(np.clip(template_fraction, 0.24, 1.0))
    required_inliers = max(12.0, float(min_inliers) * template_fraction)
    required_matches = max(60.0, float(min_matches) * template_fraction)
    return required_inliers, required_matches


def chart_status(record: dict[str, Any], min_inliers: int, min_matches: int) -> tuple[str, float]:
    source = str(record.get("source", "") or "")
    if source.startswith("detector_"):
        confidence = float(record.get("chart_detector_confidence", record.get("detector_confidence", 0.0)) or 0.0)
        min_conf = float(record.get("detector_min_conf", 0.0) or 0.0)
        return ("chart_detected", confidence) if confidence >= min_conf else ("chart_detection_failed", confidence)
    inliers = float(record.get("inliers", 0) or 0)
    matches = float(record.get("matches", 0) or 0)
    required_inliers, required_matches = chart_required_thresholds(record, min_inliers, min_matches)
    confidence = compute_chart_confidence(inliers, matches, required_inliers, required_matches)
    if bool(record.get("chart_quality_ok", 0)):
        return "chart_detected", confidence
    if inliers < required_inliers or matches < required_matches:
        return "chart_detection_failed", confidence
    return "chart_detected", confidence


def _polygon_mask(height: int, width: int, polygon: np.ndarray, offset_xy: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    shifted = polygon.copy()
    shifted[:, 0] -= float(offset_xy[0])
    shifted[:, 1] -= float(offset_xy[1])
    cv2.fillPoly(mask, [np.round(shifted).astype(np.int32)], 255)
    return mask


def box_chart_overlap_ratio(box: DetectionCandidate, chart_polygon: np.ndarray) -> float:
    width = max(int(math.ceil(box.x2 - box.x1)), 1)
    height = max(int(math.ceil(box.y2 - box.y1)), 1)
    mask = _polygon_mask(height, width, chart_polygon, offset_xy=(box.x1, box.y1))
    overlap = float((mask > 0).sum())
    box_area = max(float(width * height), 1.0)
    return overlap / box_area


def select_target_box(
    candidates: Iterable[DetectionCandidate],
    chart_polygon: np.ndarray,
    max_chart_overlap_ratio: float,
) -> BoxSelection | None:
    chart_center = polygon_center(chart_polygon)
    ranked: list[BoxSelection] = []
    for candidate in candidates:
        overlap_ratio = box_chart_overlap_ratio(candidate, chart_polygon)
        if overlap_ratio > max_chart_overlap_ratio:
            continue
        cx, cy = candidate.center
        distance = float(np.hypot(cx - chart_center[0], cy - chart_center[1]))
        ranked.append(
            BoxSelection(
                candidate=candidate,
                overlap_ratio=overlap_ratio,
                distance_to_chart=distance,
            )
        )
    if not ranked:
        return None
    ranked.sort(
        key=lambda item: (
            item.distance_to_chart,
            -item.candidate.area,
            -item.candidate.confidence,
        )
    )
    return ranked[0]


def shrink_box(box: DetectionCandidate, scale: float, image_width: int, image_height: int) -> tuple[int, int, int, int]:
    cx, cy = box.center
    width = max((box.x2 - box.x1) * scale, 2.0)
    height = max((box.y2 - box.y1) * scale, 2.0)
    x1 = max(0, int(round(cx - width / 2.0)))
    y1 = max(0, int(round(cy - height / 2.0)))
    x2 = min(image_width, int(round(cx + width / 2.0)))
    y2 = min(image_height, int(round(cy + height / 2.0)))
    x2 = max(x2, x1 + 1)
    y2 = max(y2, y1 + 1)
    return x1, y1, x2, y2


def extract_roi_lab_pixels(
    image_rgb: np.ndarray,
    inner_roi: tuple[int, int, int, int],
    chart_polygon: np.ndarray,
    coral_seg_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    x1, y1, x2, y2 = inner_roi
    crop = image_rgb[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("Inner ROI crop is empty.")
    chart_mask = _polygon_mask(crop.shape[0], crop.shape[1], chart_polygon, offset_xy=(x1, y1))
    valid_mask = chart_mask == 0

    seg_used = False
    seg_pixel_count = 0.0
    if coral_seg_mask is not None:
        seg_crop = coral_seg_mask[y1:y2, x1:x2]
        seg_valid = (seg_crop > 0) & valid_mask
        seg_pixel_count = float(seg_valid.sum())
        if seg_pixel_count > 0:
            valid_mask = seg_valid
            seg_used = True

    if not np.any(valid_mask):
        raise ValueError("Inner ROI is fully covered by the chart polygon.")
    coral_rgb_pixels = crop[valid_mask].reshape(-1, 1, 3)
    coral_lab_pixels = rgb2lab(coral_rgb_pixels).reshape(-1, 3)
    stats = {
        "roi_area_pixels": float(crop.shape[0] * crop.shape[1]),
        "analysis_pixel_count": float(valid_mask.sum()),
        "chart_excluded_pixels": float((chart_mask > 0).sum()),
        "seg_used": float(seg_used),
        "seg_pixel_count": seg_pixel_count,
    }
    return coral_lab_pixels, stats


def _adaptive_winsorize_bounds(channel: np.ndarray, default_low: float, default_high: float) -> tuple[float, float]:
    """Choose winsorize percentiles based on the channel's IQR."""
    q25 = float(np.percentile(channel, 25))
    q75 = float(np.percentile(channel, 75))
    iqr = q75 - q25
    if iqr < 5.0:
        return 5.0, 95.0
    if iqr > 20.0:
        return 10.0, 90.0
    return default_low, default_high


def winsorize_lab_pixels(
    coral_lab_pixels: np.ndarray,
    low_pct: float,
    high_pct: float,
    adaptive: bool = True,
) -> np.ndarray:
    if coral_lab_pixels.size == 0:
        raise ValueError("No ROI pixels available for measurement.")
    clipped = coral_lab_pixels.astype(np.float32).copy()
    for channel in range(clipped.shape[1]):
        if adaptive:
            lo, hi = _adaptive_winsorize_bounds(clipped[:, channel], low_pct, high_pct)
        else:
            lo, hi = low_pct, high_pct
        low = np.percentile(clipped[:, channel], lo)
        high = np.percentile(clipped[:, channel], hi)
        clipped[:, channel] = np.clip(clipped[:, channel], low, high)
    return clipped


def _subsample_lab_pixels(
    coral_lab_pixels: np.ndarray,
    max_pixels: int | None,
    rng: np.random.Generator,
) -> np.ndarray:
    if max_pixels is None or len(coral_lab_pixels) <= int(max_pixels):
        return coral_lab_pixels
    indices = rng.choice(len(coral_lab_pixels), size=int(max_pixels), replace=False)
    return coral_lab_pixels[indices]


def _hue_percentages_from_ab(ab_pixels: np.ndarray, swatch_table: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    centroids = hue_ab_centroids(swatch_table)
    distances = np.linalg.norm(ab_pixels[:, None, :] - centroids[None, :, :], axis=2)
    assignments = distances.argmin(axis=1)
    counts = np.bincount(assignments, minlength=len(HUE_GROUPS)).astype(float)
    proportions = counts / max(float(len(assignments)), 1.0)
    pct_map = {hue: float(proportions[index]) for index, hue in enumerate(HUE_GROUPS)}
    med_distances = {hue: float(np.median(distances[:, index])) for index, hue in enumerate(HUE_GROUPS)}
    return pct_map, med_distances


def _score_percentages_from_lightness(
    lightness: np.ndarray,
    swatch_table: pd.DataFrame,
    hue: str | None = None,
) -> dict[int, float]:
    if hue is not None:
        refs = score_lightness_references_by_hue(swatch_table, hue)
    else:
        refs = score_lightness_references(swatch_table)
    distances = np.abs(lightness[:, None] - refs[None, :])
    assignments = distances.argmin(axis=1)
    counts = np.bincount(assignments, minlength=len(SCORE_LEVELS)).astype(float)
    proportions = counts / max(float(len(assignments)), 1.0)
    return {score: float(proportions[index]) for index, score in enumerate(SCORE_LEVELS)}


def measure_lab_pixels(
    coral_lab_pixels: np.ndarray,
    swatch_table: pd.DataFrame,
    winsorize_low_pct: float,
    winsorize_high_pct: float,
    max_measurement_pixels: int | None = 200000,
    bootstrap_iterations: int = 64,
    bootstrap_max_pixels: int | None = 20000,
    random_seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(random_seed)
    working_pixels = _subsample_lab_pixels(coral_lab_pixels, max_measurement_pixels, rng)
    clipped = winsorize_lab_pixels(working_pixels, winsorize_low_pct, winsorize_high_pct)
    lightness = clipped[:, 0]
    ab_pixels = clipped[:, 1:3]
    median_l = float(np.median(lightness))
    median_ab = np.median(ab_pixels, axis=0)

    hue_pct, hue_median_distances = _hue_percentages_from_ab(ab_pixels, swatch_table)
    dominant_share = max(hue_pct.values())
    tied = [hue for hue, pct in hue_pct.items() if math.isclose(pct, dominant_share, rel_tol=0.0, abs_tol=1e-9)]
    pred_hue = min(tied, key=lambda hue: hue_median_distances[hue])

    pred_score_continuous, score_distances = interpolate_score_from_lightness(median_l, swatch_table, hue=pred_hue)
    pred_score_continuous = float(np.clip(pred_score_continuous, 1.0, 6.0))
    pred_score_rounded = int(np.clip(round(pred_score_continuous), 1, 6))
    pred_bleaching_severity_continuous = float(7.0 - pred_score_continuous)
    pred_bleaching_severity_rounded = int(np.clip(round(pred_bleaching_severity_continuous), 1, 6))
    score_pct = _score_percentages_from_lightness(lightness, swatch_table, hue=pred_hue)

    boot_source = _subsample_lab_pixels(lightness, bootstrap_max_pixels, rng)
    n_pixels = len(boot_source)
    n_boot = max(int(bootstrap_iterations), 1)
    boot_scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n_pixels, size=n_pixels)
        boot_l = float(np.median(boot_source[idx]))
        s, _ = interpolate_score_from_lightness(boot_l, swatch_table, hue=pred_hue)
        boot_scores[i] = float(np.clip(s, 1.0, 6.0))
    score_ci_low = float(np.percentile(boot_scores, 2.5))
    score_ci_high = float(np.percentile(boot_scores, 97.5))
    score_ci_width = score_ci_high - score_ci_low

    hue_probs = np.array([hue_pct[h] for h in HUE_GROUPS], dtype=float)
    hue_probs = hue_probs[hue_probs > 0]
    hue_entropy = float(-np.sum(hue_probs * np.log(hue_probs))) if len(hue_probs) > 1 else 0.0

    score_probs = np.array([score_pct[s] for s in SCORE_LEVELS], dtype=float)
    score_probs = score_probs[score_probs > 0]
    score_entropy = float(-np.sum(score_probs * np.log(score_probs))) if len(score_probs) > 1 else 0.0

    l_iqr = float(np.percentile(lightness, 75) - np.percentile(lightness, 25))

    return {
        "pred_score_continuous": pred_score_continuous,
        "pred_score_rounded": pred_score_rounded,
        "pred_bleaching_severity_continuous": pred_bleaching_severity_continuous,
        "pred_bleaching_severity_rounded": pred_bleaching_severity_rounded,
        "pred_hue": pred_hue,
        "pred_category": f"{pred_hue}{pred_score_rounded}",
        "coral_lab_l": median_l,
        "coral_lab_a": float(median_ab[0]),
        "coral_lab_b": float(median_ab[1]),
        "dominant_hue_pct": float(hue_pct[pred_hue]),
        "score_ci_low": score_ci_low,
        "score_ci_high": score_ci_high,
        "score_ci_width": score_ci_width,
        "hue_entropy": hue_entropy,
        "score_entropy": score_entropy,
        "lightness_iqr": l_iqr,
        **{f"hue_pct_{hue.lower()}": pct for hue, pct in hue_pct.items()},
        **{f"hue_distance_{hue.lower()}": dist for hue, dist in hue_median_distances.items()},
        **{f"score_pct_{score}": pct for score, pct in score_pct.items()},
        **{f"score_distance_{index + 1}": dist for index, dist in enumerate(score_distances)},
    }


def box_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    return float(inter_area / denom) if denom > 0 else 0.0
