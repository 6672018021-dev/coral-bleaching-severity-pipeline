"""Ensemble logic for merging detections from multiple open-vocabulary backends."""

from __future__ import annotations

from typing import Any

import numpy as np

from .auto_box import BoxSelection, box_chart_overlap_ratio, box_iou, polygon_center
from .open_vocab_detectors import DetectionCandidate


def _intersection_box(a: DetectionCandidate, b: DetectionCandidate) -> DetectionCandidate | None:
    """Return the spatial intersection of two detection boxes, or None if they don't overlap."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return DetectionCandidate(
        label=f"{a.label}+{b.label}",
        confidence=(a.confidence + b.confidence) / 2.0,
        x1=ix1,
        y1=iy1,
        x2=ix2,
        y2=iy2,
    )


def ensemble_detections(
    candidates_a: list[DetectionCandidate],
    candidates_b: list[DetectionCandidate],
    iou_threshold: float = 0.3,
) -> list[tuple[DetectionCandidate, bool]]:
    """Merge detections from two backends.

    Returns a list of ``(candidate, agreed)`` tuples where *agreed* is True
    when the candidate arose from the intersection of two overlapping
    detections (i.e. both backends saw this region).
    """
    merged: list[tuple[DetectionCandidate, bool]] = []
    used_b: set[int] = set()

    for a in candidates_a:
        best_iou = 0.0
        best_j = -1
        for j, b in enumerate(candidates_b):
            if j in used_b:
                continue
            iou = box_iou(
                (a.x1, a.y1, a.x2, a.y2),
                (b.x1, b.y1, b.x2, b.y2),
            )
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_iou >= iou_threshold and best_j >= 0:
            intersection = _intersection_box(a, candidates_b[best_j])
            if intersection is not None:
                merged.append((intersection, True))
            else:
                merged.append((a, False))
            used_b.add(best_j)
        else:
            merged.append((a, False))

    for j, b in enumerate(candidates_b):
        if j not in used_b:
            merged.append((b, False))

    return merged


def select_target_box_ensemble(
    merged: list[tuple[DetectionCandidate, bool]],
    chart_polygon: np.ndarray,
    max_chart_overlap_ratio: float,
    image_area: float,
    w_confidence: float = 0.3,
    w_area: float = 0.2,
    w_no_overlap: float = 0.2,
    w_agreement: float = 0.3,
) -> BoxSelection | None:
    """Multi-criterion box selection with agreement bonus."""
    chart_center = polygon_center(chart_polygon)
    ranked: list[tuple[BoxSelection, float]] = []

    for candidate, agreed in merged:
        overlap_ratio = box_chart_overlap_ratio(candidate, chart_polygon)
        if overlap_ratio > max_chart_overlap_ratio:
            continue
        cx, cy = candidate.center
        distance = float(np.hypot(cx - chart_center[0], cy - chart_center[1]))
        area_ratio = min(candidate.area / max(image_area, 1.0), 1.0)
        score = (
            w_confidence * candidate.confidence
            + w_area * area_ratio
            + w_no_overlap * (1.0 - overlap_ratio)
            + w_agreement * (1.0 if agreed else 0.0)
        )
        ranked.append(
            (
                BoxSelection(
                    candidate=candidate,
                    overlap_ratio=overlap_ratio,
                    distance_to_chart=distance,
                ),
                score,
            )
        )

    if not ranked:
        return None
    ranked.sort(key=lambda item: -item[1])
    return ranked[0][0]
