"""Auto-proposal utilities for chart corner initialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ReferenceTemplate:
    template_id: str
    image: np.ndarray
    x0: int
    y0: int
    x1: int
    y1: int
    fraction: float


@dataclass(frozen=True)
class PreparedReferenceTemplate:
    template: ReferenceTemplate
    kp_ref: tuple[cv2.KeyPoint, ...]
    des_ref: np.ndarray
    norm: int
    ratio: float
    reference_width: int
    reference_height: int


_PREPARED_TEMPLATE_CACHE: dict[tuple[str, str, int], list[PreparedReferenceTemplate]] = {}


def _make_detector(method: str, nfeatures: int):
    if method == "sift" and hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=nfeatures), cv2.NORM_L2, 0.78
    return cv2.ORB_create(nfeatures=nfeatures), cv2.NORM_HAMMING, 0.75


def _prepare_image_features(image: np.ndarray, method: str, orb_features: int):
    detector, norm, ratio = _make_detector(method, orb_features)
    kp_img, des_img = detector.detectAndCompute(image, None)
    if des_img is None:
        return None
    return kp_img, des_img, norm, ratio


def _attempt_homography(
    prepared_template: PreparedReferenceTemplate,
    kp_img: tuple[cv2.KeyPoint, ...],
    des_img: np.ndarray,
):
    des_ref = prepared_template.des_ref
    matcher = cv2.BFMatcher(prepared_template.norm)
    knn = matcher.knnMatch(des_ref, des_img, k=2)
    good = []
    for pair in knn:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < prepared_template.ratio * n.distance:
            good.append(m)
    if len(good) < 10:
        return None
    src = np.float32([prepared_template.kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_img[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    transform, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if transform is None or mask is None:
        return None
    return transform, mask, len(good)


def _grid_crop_bounds(
    image_width: int,
    image_height: int,
    row0: int,
    row1: int,
    col0: int,
    col1: int,
    grid_size: int = 7,
) -> tuple[int, int, int, int]:
    x0 = int(round(col0 * image_width / grid_size))
    y0 = int(round(row0 * image_height / grid_size))
    x1 = int(round(col1 * image_width / grid_size))
    y1 = int(round(row1 * image_height / grid_size))
    return x0, y0, x1, y1


def _reference_templates(reference: np.ndarray) -> list[ReferenceTemplate]:
    image_height, image_width = reference.shape[:2]
    specs = [
        ("full", 0, 7, 0, 7),
        ("left_half", 0, 7, 0, 4),
        ("right_half", 0, 7, 3, 7),
        ("top_half", 0, 4, 0, 7),
        ("bottom_half", 3, 7, 0, 7),
        ("top_left", 0, 4, 0, 4),
        ("top_right", 0, 4, 3, 7),
        ("bottom_left", 3, 7, 0, 4),
        ("bottom_right", 3, 7, 3, 7),
        ("top_strip", 0, 2, 0, 7),
        ("bottom_strip", 5, 7, 0, 7),
        ("left_strip", 0, 7, 0, 2),
        ("right_strip", 0, 7, 5, 7),
    ]
    templates: list[ReferenceTemplate] = []
    full_area = float(image_width * image_height)
    for template_id, row0, row1, col0, col1 in specs:
        x0, y0, x1, y1 = _grid_crop_bounds(image_width, image_height, row0, row1, col0, col1)
        crop = reference[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        fraction = float(((x1 - x0) * (y1 - y0)) / max(full_area, 1.0))
        templates.append(
            ReferenceTemplate(
                template_id=template_id,
                image=crop,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                fraction=fraction,
            )
        )
    return templates


def _prepared_reference_templates(reference_path: str | Path, method: str, orb_features: int) -> list[PreparedReferenceTemplate]:
    cache_key = (str(reference_path), method, orb_features)
    if cache_key in _PREPARED_TEMPLATE_CACHE:
        return _PREPARED_TEMPLATE_CACHE[cache_key]
    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        _PREPARED_TEMPLATE_CACHE[cache_key] = []
        return []
    detector, norm, ratio = _make_detector(method, orb_features)
    prepared: list[PreparedReferenceTemplate] = []
    for template in _reference_templates(reference):
        kp_ref, des_ref = detector.detectAndCompute(template.image, None)
        if des_ref is None or len(kp_ref) < 10:
            continue
        prepared.append(
            PreparedReferenceTemplate(
                template=template,
                kp_ref=tuple(kp_ref),
                des_ref=des_ref,
                norm=norm,
                ratio=ratio,
                reference_width=reference.shape[1],
                reference_height=reference.shape[0],
            )
        )
    _PREPARED_TEMPLATE_CACHE[cache_key] = prepared
    return prepared


def _validate_and_score(
    prepared: PreparedReferenceTemplate,
    transform: np.ndarray,
    mask: np.ndarray,
    match_count: int,
    scale: float,
    image_w: int,
    image_h: int,
    method: str,
    inferred_image_id: str,
) -> dict[str, object] | None:
    """Validate a homography result and return a scored candidate or None."""
    full_corners = np.float32(
        [
            [-prepared.template.x0, -prepared.template.y0],
            [prepared.reference_width - 1 - prepared.template.x0, -prepared.template.y0],
            [prepared.reference_width - 1 - prepared.template.x0, prepared.reference_height - 1 - prepared.template.y0],
            [-prepared.template.x0, prepared.reference_height - 1 - prepared.template.y0],
        ]
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(full_corners, transform).reshape(-1, 2)
    projected /= scale
    polygon = projected.astype(np.float32)
    area = abs(cv2.contourArea(polygon))
    if area < 0.002 * image_w * image_h:
        return None
    if not cv2.isContourConvex(polygon.reshape(-1, 1, 2)):
        return None
    edge_lengths = [
        float(np.linalg.norm(polygon[i] - polygon[(i + 1) % 4]))
        for i in range(4)
    ]
    if min(edge_lengths) < 0.02 * min(image_w, image_h):
        return None
    if (
        polygon[:, 0].min() < -0.35 * image_w
        or polygon[:, 1].min() < -0.35 * image_h
        or polygon[:, 0].max() > 1.35 * image_w
        or polygon[:, 1].max() > 1.35 * image_h
    ):
        return None
    inliers = int(mask.sum())
    score = inliers * 10 + match_count + int(area / 10000) + int(prepared.template.fraction * 100)
    return {
        "image_id": inferred_image_id,
        "x_tl": float(projected[0][0]),
        "y_tl": float(projected[0][1]),
        "x_tr": float(projected[1][0]),
        "y_tr": float(projected[1][1]),
        "x_br": float(projected[2][0]),
        "y_br": float(projected[2][1]),
        "x_bl": float(projected[3][0]),
        "y_bl": float(projected[3][1]),
        "source": f"auto_{method}_{prepared.template.template_id}",
        "verified": 0,
        "inliers": inliers,
        "matches": match_count,
        "template_id": prepared.template.template_id,
        "template_fraction": float(prepared.template.fraction),
        "_score": score,
    }


_TIER_1_IDS = {"full"}
_TIER_2_IDS = {"left_half", "right_half", "top_half", "bottom_half"}


def propose_chart_corners_for_image(
    image_path: str | Path | np.ndarray,
    reference_paths: str | Path | Iterable[str | Path],
    max_dim: int = 1400,
    orb_features: int = 2500,
    image_id: str | None = None,
    early_exit_inliers: int = 80,
    early_exit_ratio: float = 0.6,
) -> dict[str, object] | None:
    if isinstance(image_path, np.ndarray):
        if image_path.ndim == 3:
            image = cv2.cvtColor(image_path, cv2.COLOR_BGR2GRAY) if image_path.shape[2] == 3 else image_path[:, :, 0]
        else:
            image = image_path
        inferred_image_id = image_id or "in_memory"
    else:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return None
        inferred_image_id = image_id or Path(image_path).stem

    scale = min(1.0, max_dim / max(image.shape[:2]))
    if scale < 1.0:
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = image

    refs = [reference_paths] if isinstance(reference_paths, (str, Path)) else list(reference_paths)
    best = None
    image_h, image_w = image.shape[:2]

    image_features_cache: dict[str, tuple | None] = {}

    def _get_image_features(method: str):
        if method not in image_features_cache:
            image_features_cache[method] = _prepare_image_features(small, method, orb_features)
        return image_features_cache[method]

    def _is_early_exit(candidate: dict) -> bool:
        """Check if we found a high-confidence match and can stop searching."""
        inliers = candidate["inliers"]
        matches = candidate["matches"]
        if inliers >= early_exit_inliers and matches > 0:
            if float(inliers) / float(matches) >= early_exit_ratio:
                return True
        return False

    def _try_templates(templates, method, reference_path):
        """Try a list of prepared templates and return True if early exit triggered."""
        nonlocal best
        feats = _get_image_features(method)
        if feats is None:
            return False
        kp_img, des_img, _, _ = feats
        for prepared in templates:
            attempt = _attempt_homography(prepared, kp_img, des_img)
            if attempt is None:
                continue
            transform, mask, match_count = attempt
            candidate = _validate_and_score(
                prepared, transform, mask, match_count,
                scale, image_w, image_h, method, inferred_image_id,
            )
            if candidate is None:
                continue
            if best is None or candidate["_score"] > best["_score"]:
                best = candidate
                if _is_early_exit(best):
                    return True
        return False

    for reference_path in refs:
        for method in ("sift", "orb"):
            all_prepared = _prepared_reference_templates(reference_path, method, orb_features)
            tier1 = [p for p in all_prepared if p.template.template_id in _TIER_1_IDS]
            tier2 = [p for p in all_prepared if p.template.template_id in _TIER_2_IDS]
            tier3 = [p for p in all_prepared if p.template.template_id not in _TIER_1_IDS and p.template.template_id not in _TIER_2_IDS]

            if _try_templates(tier1, method, reference_path):
                best.pop("_score", None)
                return best

            if _try_templates(tier2, method, reference_path):
                best.pop("_score", None)
                return best

            if _try_templates(tier3, method, reference_path):
                best.pop("_score", None)
                return best

    if best is None:
        return None
    best.pop("_score", None)
    return best


def proposals_to_dataframe(records: list[dict[str, object]]) -> pd.DataFrame:
    base_columns = [
        "image_id",
        "x_tl", "y_tl",
        "x_tr", "y_tr",
        "x_br", "y_br",
        "x_bl", "y_bl",
        "source",
        "verified",
        "inliers",
        "matches",
        "template_id",
        "template_fraction",
    ]
    if not records:
        return pd.DataFrame(columns=base_columns)
    return pd.DataFrame(records).reindex(columns=base_columns).sort_values("image_id").reset_index(drop=True)
