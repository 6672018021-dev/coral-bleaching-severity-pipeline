"""Two-branch CoralWatch mapping from corrected coral colors to chart swatches."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .constants import HUE_GROUPS, SCORE_LEVELS


def score_lightness_references(swatch_table: pd.DataFrame) -> np.ndarray:
    grouped = (
        swatch_table.groupby("score", as_index=False)["lab_l"]
        .mean()
        .set_index("score")
        .reindex(SCORE_LEVELS)
    )
    return grouped["lab_l"].to_numpy(dtype=float)


def score_lightness_references_by_hue(swatch_table: pd.DataFrame, hue: str) -> np.ndarray:
    """Return per-score L* references for a single hue column (B/C/D/E).

    Falls back to the hue-averaged references when the requested hue has
    fewer than two distinct score levels in the swatch table.
    """
    hue_rows = swatch_table[swatch_table["hue"] == hue]
    if hue_rows["score"].nunique() < 2:
        return score_lightness_references(swatch_table)
    grouped = (
        hue_rows.groupby("score", as_index=False)["lab_l"]
        .mean()
        .set_index("score")
        .reindex(SCORE_LEVELS)
    )
    refs = grouped["lab_l"].to_numpy(dtype=float)
    nans = np.isnan(refs)
    if nans.any():
        indices = np.arange(len(refs))
        refs[nans] = np.interp(indices[nans], indices[~nans], refs[~nans])
    return refs


def hue_ab_centroids(swatch_table: pd.DataFrame) -> np.ndarray:
    grouped = (
        swatch_table.groupby("hue", as_index=False)[["lab_a", "lab_b"]]
        .mean()
        .set_index("hue")
        .reindex(HUE_GROUPS)
    )
    return grouped[["lab_a", "lab_b"]].to_numpy(dtype=float)


def interpolate_score_from_lightness(
    coral_lightness: float,
    swatch_table: pd.DataFrame,
    hue: str | None = None,
) -> tuple[float, list[float]]:
    if hue is not None:
        score_refs = score_lightness_references_by_hue(swatch_table, hue)
    else:
        score_refs = score_lightness_references(swatch_table)
    distances = np.abs(score_refs - coral_lightness).tolist()
    if coral_lightness >= score_refs[0]:
        return 1.0, distances
    if coral_lightness <= score_refs[-1]:
        return float(len(score_refs)), distances

    for index in range(len(score_refs) - 1):
        upper = float(score_refs[index])
        lower = float(score_refs[index + 1])
        if upper >= coral_lightness >= lower:
            if math.isclose(upper, lower):
                return float(index + 1), distances
            t = (upper - coral_lightness) / (upper - lower)
            return float((index + 1) + t), distances

    nearest_index = int(np.argmin(np.abs(score_refs - coral_lightness)))
    return float(nearest_index + 1), distances

