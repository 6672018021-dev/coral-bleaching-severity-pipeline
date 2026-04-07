"""Annotation contracts and dataset bookkeeping helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image

from .constants import HUE_GROUPS, SCORE_LEVELS


def iter_image_paths(raw_dataset_dir: str | Path, extensions: Iterable[str]) -> list[Path]:
    raw_dataset_dir = Path(raw_dataset_dir)
    valid = {ext.lower() for ext in extensions}
    return sorted(
        path for path in raw_dataset_dir.iterdir()
        if path.is_file() and path.suffix.lower() in valid
    )


def create_image_index(raw_dataset_dir: str | Path, extensions: Iterable[str]) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for image_path in iter_image_paths(raw_dataset_dir, extensions):
        with Image.open(image_path) as image:
            width, height = image.size
        records.append(
            {
                "image_id": image_path.stem,
                "file_name": image_path.name,
                "file_path": str(image_path.as_posix()),
                "width": width,
                "height": height,
            }
        )
    return pd.DataFrame(records).sort_values("image_id").reset_index(drop=True)


def create_empty_chart_corners(image_index: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "image_id",
        "x_tl", "y_tl",
        "x_tr", "y_tr",
        "x_br", "y_br",
        "x_bl", "y_bl",
        "source",
        "verified",
    ]
    df = pd.DataFrame({"image_id": image_index["image_id"]})
    for column in columns[1:-2]:
        df[column] = np.nan
    df["source"] = ""
    df["verified"] = 0
    return df[columns]


def create_empty_health_labels(image_index: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": image_index["image_id"],
            "hue_gt": "",
            "score_gt": "",
            "category_gt": "",
            "annotator": "",
            "notes": "",
        }
    )
