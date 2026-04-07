"""Chart swatch extraction utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from skimage.color import rgb2lab

from .constants import HUE_GROUPS, SCORE_LEVELS


def _cell_bounds(row: int, col: int, size: int, grid_size: int, margin: float) -> tuple[int, int, int, int]:
    cell = size / grid_size
    x0 = int(round(col * cell + margin * cell))
    y0 = int(round(row * cell + margin * cell))
    x1 = int(round((col + 1) * cell - margin * cell))
    y1 = int(round((row + 1) * cell - margin * cell))
    return x0, y0, x1, y1


def swatch_grid_positions() -> list[tuple[str, int, int]]:
    positions: list[tuple[str, int, int]] = []
    for index, score in enumerate(SCORE_LEVELS):
        positions.append((f"B{score}", 0, index))
    for index, score in enumerate(SCORE_LEVELS):
        positions.append((f"C{score}", index, 6))
    for index, score in enumerate(SCORE_LEVELS):
        positions.append((f"D{score}", 6, 6 - index))
    for index, score in enumerate(SCORE_LEVELS):
        positions.append((f"E{score}", 6 - index, 0))
    return positions


def extract_reference_swatch_table(
    image_path: str | Path,
    canonical_size: int,
    grid_size: int,
    sample_margin: float,
) -> pd.DataFrame:
    image = Image.open(image_path).convert("RGB").resize((canonical_size, canonical_size))
    rgb = np.asarray(image).astype(np.float32) / 255.0
    records: list[dict[str, float | int | str]] = []

    for swatch_id, row, col in swatch_grid_positions():
        x0, y0, x1, y1 = _cell_bounds(row, col, canonical_size, grid_size, sample_margin)
        patch = rgb[y0:y1, x0:x1]
        mean_rgb = patch.reshape(-1, 3).mean(axis=0)
        lab = rgb2lab(mean_rgb.reshape(1, 1, 3)).reshape(3)
        hue = swatch_id[0]
        score = int(swatch_id[1])
        records.append(
            {
                "swatch_id": swatch_id,
                "hue": hue,
                "score": score,
                "row": row,
                "col": col,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "r": mean_rgb[0],
                "g": mean_rgb[1],
                "b": mean_rgb[2],
                "lab_l": lab[0],
                "lab_a": lab[1],
                "lab_b": lab[2],
            }
        )
    return pd.DataFrame(records)


def save_reference_preview(
    source_image_path: str | Path,
    output_path: str | Path,
    swatch_table: pd.DataFrame,
    canonical_size: int,
) -> None:
    image = Image.open(source_image_path).convert("RGB").resize((canonical_size, canonical_size))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for row in swatch_table.itertuples(index=False):
        draw.rectangle([(row.x0, row.y0), (row.x1, row.y1)], outline="black", width=3)
        draw.text((row.x0 + 6, row.y0 + 6), row.swatch_id, fill="black", font=font)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def rectify_chart(image_bgr: np.ndarray, corners: Iterable[tuple[float, float]], canonical_size: int) -> np.ndarray:
    src = np.array(list(corners), dtype=np.float32)
    dst = np.array(
        [
            [0, 0],
            [canonical_size - 1, 0],
            [canonical_size - 1, canonical_size - 1],
            [0, canonical_size - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image_bgr, transform, (canonical_size, canonical_size))
