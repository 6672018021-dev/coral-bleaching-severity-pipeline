"""Chart-based color correction utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

from .chart_reference import rectify_chart


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Unable to read image {image_path}.")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def corners_from_row(corners_row: pd.Series) -> list[tuple[float, float]]:
    return [
        (float(corners_row["x_tl"]), float(corners_row["y_tl"])),
        (float(corners_row["x_tr"]), float(corners_row["y_tr"])),
        (float(corners_row["x_br"]), float(corners_row["y_br"])),
        (float(corners_row["x_bl"]), float(corners_row["y_bl"])),
    ]


def _sample_rectified_swatches(
    rectified_rgb: np.ndarray,
    swatch_table: pd.DataFrame,
    nonblack_threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for sw in swatch_table.itertuples(index=False):
        patch = rectified_rgb[sw.y0:sw.y1, sw.x0:sw.x1]
        valid_pixels = np.any(patch > nonblack_threshold, axis=2)
        visible_fraction = float(valid_pixels.mean()) if valid_pixels.size else 0.0
        flat = patch[valid_pixels] if np.any(valid_pixels) else patch.reshape(-1, 3)
        mean_rgb = patch.reshape(-1, 3).mean(axis=0)
        if len(flat) > 0:
            mean_rgb = flat.mean(axis=0)
        lab = rgb2lab(mean_rgb.reshape(1, 1, 3)).reshape(3)
        rows.append(
            {
                "swatch_id": sw.swatch_id,
                "visible_fraction": visible_fraction,
                "obs_r": mean_rgb[0],
                "obs_g": mean_rgb[1],
                "obs_b": mean_rgb[2],
                "obs_lab_l": lab[0],
                "obs_lab_a": lab[1],
                "obs_lab_b": lab[2],
            }
        )
    return pd.DataFrame(rows)


def fit_linear_color_transform(observed_rgb: np.ndarray, reference_rgb: np.ndarray) -> np.ndarray:
    x = np.concatenate([observed_rgb, np.ones((observed_rgb.shape[0], 1))], axis=1)
    return np.linalg.lstsq(x, reference_rgb, rcond=None)[0]


def fit_quadratic_color_transform(observed_rgb: np.ndarray, reference_rgb: np.ndarray) -> np.ndarray:
    x = _quadratic_features(observed_rgb)
    return np.linalg.lstsq(x, reference_rgb, rcond=None)[0]


def apply_linear_transform(image_rgb: np.ndarray, transform: np.ndarray) -> np.ndarray:
    flat = image_rgb.reshape(-1, 3)
    x = np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1)
    corrected = x @ transform
    corrected = np.clip(corrected, 0.0, 1.0)
    return corrected.reshape(image_rgb.shape)


def _quadratic_features(rgb: np.ndarray) -> np.ndarray:
    flat = rgb.reshape(-1, 3)
    r = flat[:, 0]
    g = flat[:, 1]
    b = flat[:, 2]
    return np.column_stack([r, g, b, r * r, g * g, b * b, r * g, r * b, g * b, np.ones(len(flat))])


def apply_quadratic_transform(image_rgb: np.ndarray, transform: np.ndarray) -> np.ndarray:
    corrected = _quadratic_features(image_rgb) @ transform
    corrected = np.clip(corrected, 0.0, 1.0)
    return corrected.reshape(image_rgb.shape)


def apply_nearest_palette_transform(
    image_rgb: np.ndarray,
    observed_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    chunk_size: int = 200000,
) -> np.ndarray:
    flat = image_rgb.reshape(-1, 3).astype(np.float32)
    observed = np.asarray(observed_rgb, dtype=np.float32)
    reference = np.asarray(reference_rgb, dtype=np.float32)
    corrected = np.empty_like(flat)
    chunk = max(int(chunk_size), 1)
    for start in range(0, len(flat), chunk):
        stop = min(start + chunk, len(flat))
        pixels = flat[start:stop]
        distances = np.sum((pixels[:, None, :] - observed[None, :, :]) ** 2, axis=2)
        nearest = distances.argmin(axis=1)
        corrected[start:stop] = reference[nearest]
    return np.clip(corrected.reshape(image_rgb.shape), 0.0, 1.0)


def _blend_lab_luminance(image_rgb: np.ndarray, corrected_rgb: np.ndarray, alpha_l: float) -> np.ndarray:
    original_lab = rgb2lab(image_rgb)
    corrected_lab = rgb2lab(corrected_rgb)
    blended_lab = corrected_lab.copy()
    blended_lab[:, :, 0] = (1.0 - float(alpha_l)) * original_lab[:, :, 0] + float(alpha_l) * corrected_lab[:, :, 0]
    return np.clip(lab2rgb(blended_lab), 0.0, 1.0)


def apply_color_transform(image_rgb: np.ndarray, transform: np.ndarray | dict[str, object]) -> np.ndarray:
    if isinstance(transform, np.ndarray):
        return apply_linear_transform(image_rgb, transform)
    kind = str(transform.get("kind", "linear"))
    if kind == "linear":
        return apply_linear_transform(image_rgb, np.asarray(transform["weights"], dtype=np.float32))
    if kind == "quadratic_rgb":
        return apply_quadratic_transform(image_rgb, np.asarray(transform["weights"], dtype=np.float32))
    if kind == "blend":
        alpha = float(transform["alpha"])
        base_corrected = apply_color_transform(image_rgb, transform["base"])
        detail_corrected = apply_color_transform(image_rgb, transform["detail"])
        return np.clip((1.0 - alpha) * base_corrected + alpha * detail_corrected, 0.0, 1.0)
    if kind == "nearest_palette":
        return apply_nearest_palette_transform(
            image_rgb,
            observed_rgb=np.asarray(transform["observed_rgb"], dtype=np.float32),
            reference_rgb=np.asarray(transform["reference_rgb"], dtype=np.float32),
            chunk_size=int(transform.get("chunk_size", 200000)),
        )
    if kind == "lab_l_blend":
        corrected_rgb = apply_color_transform(image_rgb, transform["base"])
        return _blend_lab_luminance(image_rgb, corrected_rgb, alpha_l=float(transform["alpha_l"]))
    raise ValueError(f"Unsupported color transform kind: {kind}")


def _initial_visible_mask(observed: pd.DataFrame, min_visible_fraction: float) -> np.ndarray:
    return observed["visible_fraction"].to_numpy(dtype=float) >= float(min_visible_fraction)


def _delta_e_against_reference(observed: pd.DataFrame, swatch_table: pd.DataFrame) -> np.ndarray:
    obs_lab = observed[["obs_lab_l", "obs_lab_a", "obs_lab_b"]].to_numpy()
    ref_lab = swatch_table[["lab_l", "lab_a", "lab_b"]].to_numpy()
    return deltaE_ciede2000(obs_lab.reshape(-1, 1, 3), ref_lab.reshape(-1, 1, 3)).reshape(-1)


def _compute_correction_metrics(
    observed: pd.DataFrame,
    corrected_observed: pd.DataFrame,
    used_mask: np.ndarray,
    min_visible_fraction: float,
    swatch_table: pd.DataFrame,
    image_id: str,
    chart_rotation_quarters: int,
    transform_kind: str,
    transform_blend_alpha: float,
    clip_fraction_estimate: float,
    selection_score: float,
) -> dict[str, object]:
    delta_before = _delta_e_against_reference(observed, swatch_table)
    delta_after = _delta_e_against_reference(corrected_observed, swatch_table)
    visible_mask = _initial_visible_mask(observed, min_visible_fraction)
    metric_mask = visible_mask if int(visible_mask.sum()) else np.ones(len(observed), dtype=bool)
    delta_e_mean_before = float(delta_before[metric_mask].mean())
    delta_e_mean_after = float(delta_after[metric_mask].mean())
    return {
        "image_id": image_id,
        "visible_swatch_count": int(visible_mask.sum()),
        "used_swatch_count": int(used_mask.sum()),
        "delta_e_mean_before": delta_e_mean_before,
        "delta_e_mean_after": delta_e_mean_after,
        "delta_e_median_before": float(np.median(delta_before[metric_mask])),
        "delta_e_median_after": float(np.median(delta_after[metric_mask])),
        "delta_e_improvement": float(delta_e_mean_before - delta_e_mean_after),
        "chart_rotation_quarters": int(chart_rotation_quarters),
        "transform_kind": transform_kind,
        "transform_blend_alpha": float(transform_blend_alpha),
        "clip_fraction_estimate": float(clip_fraction_estimate),
        "selection_score": float(selection_score),
    }


def _fit_transform_with_visible_swatches(
    observed: pd.DataFrame,
    swatch_table: pd.DataFrame,
    min_visible_fraction: float,
    min_visible_swatches: int,
    delta_e_outlier_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    visible_mask = _initial_visible_mask(observed, min_visible_fraction)
    if int(visible_mask.sum()) < int(min_visible_swatches):
        ranked = np.argsort(-observed["visible_fraction"].to_numpy(dtype=float))
        fallback_mask = np.zeros(len(observed), dtype=bool)
        fallback_mask[ranked[: int(min_visible_swatches)]] = True
        visible_mask = fallback_mask
    observed_rgb = observed.loc[visible_mask, ["obs_r", "obs_g", "obs_b"]].to_numpy()
    reference_rgb = swatch_table.loc[visible_mask, ["r", "g", "b"]].to_numpy()
    transform = fit_linear_color_transform(observed_rgb, reference_rgb)
    corrected_obs_rgb = apply_linear_transform(observed[["obs_r", "obs_g", "obs_b"]].to_numpy().reshape(-1, 1, 3), transform).reshape(-1, 3)
    corrected_observed = observed.copy()
    corrected_observed[["obs_r", "obs_g", "obs_b"]] = corrected_obs_rgb
    corrected_lab = rgb2lab(corrected_obs_rgb.reshape(-1, 1, 3)).reshape(-1, 3)
    corrected_observed[["obs_lab_l", "obs_lab_a", "obs_lab_b"]] = corrected_lab
    residual_delta = _delta_e_against_reference(corrected_observed, swatch_table)
    visible_residuals = residual_delta[visible_mask]
    if len(visible_residuals) >= 4:
        q25, q75 = float(np.percentile(visible_residuals, 25)), float(np.percentile(visible_residuals, 75))
        adaptive_limit = min((q75 - q25) * 2.0 + float(np.median(visible_residuals)), 12.0)
        effective_threshold = min(float(delta_e_outlier_threshold), adaptive_limit)
    else:
        effective_threshold = float(delta_e_outlier_threshold)
    refined_mask = visible_mask & (residual_delta <= effective_threshold)
    if int(refined_mask.sum()) >= int(min_visible_swatches):
        transform = fit_linear_color_transform(
            observed.loc[refined_mask, ["obs_r", "obs_g", "obs_b"]].to_numpy(),
            swatch_table.loc[refined_mask, ["r", "g", "b"]].to_numpy(),
        )
        return transform, refined_mask
    return transform, visible_mask


def _orientation_candidates(rectified_rgb: np.ndarray) -> list[tuple[int, np.ndarray]]:
    return [(rotation_quarters, np.rot90(rectified_rgb, rotation_quarters)) for rotation_quarters in range(4)]


def _build_transform_candidates(
    linear_transform: np.ndarray,
    quadratic_transform: np.ndarray,
    blend_alphas: tuple[float, ...],
    luminance_preserve_alphas: tuple[float, ...],
    palette_candidate: dict[str, object] | None,
) -> list[dict[str, object]]:
    linear_spec: dict[str, object] = {"kind": "linear", "weights": linear_transform}
    quadratic_spec: dict[str, object] = {"kind": "quadratic_rgb", "weights": quadratic_transform}
    candidates: list[dict[str, object]] = [linear_spec]
    for alpha in blend_alphas:
        candidates.append(
            {
                "kind": "blend",
                "alpha": float(alpha),
                "base": linear_spec,
                "detail": quadratic_spec,
            }
        )
    candidates.append(quadratic_spec)
    if palette_candidate is not None:
        candidates.append(palette_candidate)
    enhanced_candidates = list(candidates)
    for candidate in candidates:
        if str(candidate["kind"]) == "linear":
            continue
        for alpha_l in luminance_preserve_alphas:
            enhanced_candidates.append(
                {
                    "kind": "lab_l_blend",
                    "alpha_l": float(alpha_l),
                    "base": candidate,
                }
            )
    return enhanced_candidates


def _preview_for_scoring(image_rgb: np.ndarray, max_dim: int) -> np.ndarray:
    if max(image_rgb.shape[:2]) <= max_dim:
        return image_rgb
    scale = float(max_dim) / float(max(image_rgb.shape[:2]))
    width = max(1, int(round(image_rgb.shape[1] * scale)))
    height = max(1, int(round(image_rgb.shape[0] * scale)))
    return cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_AREA)


def compute_color_transform_from_image_rgb(
    image_rgb: np.ndarray,
    corners_row: pd.Series,
    swatch_table: pd.DataFrame,
    canonical_size: int,
    min_visible_fraction: float = 0.60,
    min_visible_swatches: int = 4,
    nonblack_threshold: float = 0.02,
    delta_e_outlier_threshold: float = 18.0,
    image_id: str = "",
    preview_max_dim: int = 512,
    clip_penalty: float = 40.0,
    blend_alphas: tuple[float, ...] = (0.50, 0.75),
    luminance_preserve_alphas: tuple[float, ...] = (0.75,),
    include_nearest_palette_candidate: bool = False,
    palette_chunk_size: int = 200000,
) -> tuple[dict[str, object], np.ndarray, dict[str, object]]:
    corners = corners_from_row(corners_row)
    rectified_bgr = rectify_chart((image_rgb[:, :, ::-1] * 255).astype(np.uint8), corners, canonical_size)
    rectified_rgb = cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    preview_rgb = _preview_for_scoring(image_rgb, max_dim=int(preview_max_dim))

    best_transform: dict[str, object] | None = None
    best_rectified_rgb: np.ndarray | None = None
    best_metrics: dict[str, object] | None = None
    best_rank: tuple[float, float, float, float] | None = None

    for rotation_quarters, oriented_rectified_rgb in _orientation_candidates(rectified_rgb):
        observed = _sample_rectified_swatches(oriented_rectified_rgb, swatch_table, nonblack_threshold=nonblack_threshold)
        linear_transform, used_mask = _fit_transform_with_visible_swatches(
            observed=observed,
            swatch_table=swatch_table,
            min_visible_fraction=min_visible_fraction,
            min_visible_swatches=min_visible_swatches,
            delta_e_outlier_threshold=delta_e_outlier_threshold,
        )
        quadratic_transform = fit_quadratic_color_transform(
            observed.loc[used_mask, ["obs_r", "obs_g", "obs_b"]].to_numpy(),
            swatch_table.loc[used_mask, ["r", "g", "b"]].to_numpy(),
        )
        palette_candidate: dict[str, object] | None = None
        if include_nearest_palette_candidate:
            palette_candidate = {
                "kind": "nearest_palette",
                "observed_rgb": observed.loc[used_mask, ["obs_r", "obs_g", "obs_b"]].to_numpy(dtype=np.float32),
                "reference_rgb": swatch_table.loc[used_mask, ["r", "g", "b"]].to_numpy(dtype=np.float32),
                "chunk_size": int(palette_chunk_size),
            }
        for transform_spec in _build_transform_candidates(
            linear_transform=linear_transform,
            quadratic_transform=quadratic_transform,
            blend_alphas=blend_alphas,
            luminance_preserve_alphas=luminance_preserve_alphas,
            palette_candidate=palette_candidate,
        ):
            corrected_obs_rgb = apply_color_transform(
                observed[["obs_r", "obs_g", "obs_b"]].to_numpy().reshape(-1, 1, 3),
                transform_spec,
            ).reshape(-1, 3)
            corrected_observed = observed.copy()
            corrected_observed[["obs_r", "obs_g", "obs_b"]] = corrected_obs_rgb
            corrected_lab = rgb2lab(corrected_obs_rgb.reshape(-1, 1, 3)).reshape(-1, 3)
            corrected_observed[["obs_lab_l", "obs_lab_a", "obs_lab_b"]] = corrected_lab
            preview_corrected = apply_color_transform(preview_rgb, transform_spec)
            clip_fraction_estimate = float(((preview_corrected <= 0.001) | (preview_corrected >= 0.999)).mean())
            metrics = _compute_correction_metrics(
                observed=observed,
                corrected_observed=corrected_observed,
                used_mask=used_mask,
                min_visible_fraction=min_visible_fraction,
                swatch_table=swatch_table,
                image_id=image_id,
                chart_rotation_quarters=rotation_quarters,
                transform_kind=str(transform_spec["kind"]),
                transform_blend_alpha=float(transform_spec.get("alpha", transform_spec.get("alpha_l", 0.0))),
                clip_fraction_estimate=clip_fraction_estimate,
                selection_score=0.0,
            )
            selection_score = float(metrics["delta_e_mean_after"]) + float(clip_penalty) * clip_fraction_estimate
            metrics["selection_score"] = selection_score
            rank = (
                selection_score,
                float(metrics["delta_e_mean_after"]),
                float(metrics["delta_e_median_after"]),
                -float(metrics["delta_e_improvement"]),
            )
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_transform = transform_spec
                best_rectified_rgb = oriented_rectified_rgb
                best_metrics = metrics

    if best_transform is None or best_rectified_rgb is None or best_metrics is None:
        raise ValueError(f"Unable to compute color transform for {image_id or 'image'}.")
    return best_transform, best_rectified_rgb, best_metrics


def process_color_correction(
    image_path: str | Path,
    corners_row: pd.Series,
    swatch_table: pd.DataFrame,
    canonical_size: int,
    min_visible_fraction: float = 0.60,
    min_visible_swatches: int = 4,
    nonblack_threshold: float = 0.02,
    delta_e_outlier_threshold: float = 18.0,
    preview_max_dim: int = 512,
    clip_penalty: float = 40.0,
    blend_alphas: tuple[float, ...] = (0.50, 0.75),
    luminance_preserve_alphas: tuple[float, ...] = (0.75,),
    include_nearest_palette_candidate: bool = False,
    palette_chunk_size: int = 200000,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    image_rgb = load_image_rgb(image_path)
    transform, rectified_rgb, metrics = compute_color_transform_from_image_rgb(
        image_rgb=image_rgb,
        corners_row=corners_row,
        swatch_table=swatch_table,
        canonical_size=canonical_size,
        min_visible_fraction=min_visible_fraction,
        min_visible_swatches=min_visible_swatches,
        nonblack_threshold=nonblack_threshold,
        delta_e_outlier_threshold=delta_e_outlier_threshold,
        image_id=Path(image_path).stem,
        preview_max_dim=preview_max_dim,
        clip_penalty=clip_penalty,
        blend_alphas=blend_alphas,
        luminance_preserve_alphas=luminance_preserve_alphas,
        include_nearest_palette_candidate=include_nearest_palette_candidate,
        palette_chunk_size=palette_chunk_size,
    )
    corrected_rgb = apply_color_transform(image_rgb, transform)
    return corrected_rgb, rectified_rgb, metrics
