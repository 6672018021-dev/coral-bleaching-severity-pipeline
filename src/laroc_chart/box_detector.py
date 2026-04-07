"""Helpers for lightweight YOLO box-detector fallbacks."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class BoxPrediction:
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    label: str

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


class YOLOBoxDetector:
    def __init__(self, model_path: str | Path, class_name: str, device: str, imgsz: int) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(model_path))
        self.class_name = class_name
        self.device = device
        self.imgsz = imgsz

    def predict_best(self, image_source: str | Path | np.ndarray, conf: float) -> BoxPrediction | None:
        result = self.model.predict(source=image_source, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        best_index = int(np.argmax(scores))
        box = boxes[best_index]
        return BoxPrediction(
            confidence=float(scores[best_index]),
            x1=float(box[0]),
            y1=float(box[1]),
            x2=float(box[2]),
            y2=float(box[3]),
            label=self.class_name,
        )


def polygon_to_xyxy(points: Iterable[tuple[float, float]]) -> tuple[float, float, float, float]:
    arr = np.asarray(list(points), dtype=float)
    return float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())


def write_yolo_detection_label(
    label_path: str | Path,
    width: int,
    height: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int = 0,
) -> None:
    cx = ((x1 + x2) / 2.0) / width
    cy = ((y1 + y2) / 2.0) / height
    w = max(0.0, x2 - x1) / width
    h = max(0.0, y2 - y1) / height
    Path(label_path).parent.mkdir(parents=True, exist_ok=True)
    Path(label_path).write_text(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8")


def build_detection_dataset_yaml(dataset_root: str | Path, output_path: str | Path, class_name: str) -> None:
    dataset_root = Path(dataset_root)
    data = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: class_name},
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def export_detection_dataset(
    labels_df: pd.DataFrame,
    dataset_root: str | Path,
    class_name: str,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Path:
    dataset_root = Path(dataset_root)
    if dataset_root.exists():
        shutil.rmtree(dataset_root)
    for split in ("train", "val"):
        (dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    labels_df = labels_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_count = max(1, int(round(len(labels_df) * val_fraction))) if len(labels_df) > 1 else 0
    val_ids = set(labels_df.head(val_count)["image_id"].tolist())

    for row in labels_df.itertuples(index=False):
        split = "val" if row.image_id in val_ids else "train"
        image_src = Path(row.file_path)
        image_dst = dataset_root / "images" / split / image_src.name
        shutil.copy2(image_src, image_dst)
        write_yolo_detection_label(
            label_path=dataset_root / "labels" / split / f"{row.image_id}.txt",
            width=int(row.width),
            height=int(row.height),
            x1=float(row.x1),
            y1=float(row.y1),
            x2=float(row.x2),
            y2=float(row.y2),
        )
    data_yaml = dataset_root / "dataset.yaml"
    build_detection_dataset_yaml(dataset_root, data_yaml, class_name)
    return data_yaml


def train_yolo_box_detector(
    data_yaml: str | Path,
    model_name: str,
    train_cfg: dict,
    run_name: str,
    project_dir: str | Path,
) -> None:
    from ultralytics import YOLO

    model = YOLO(model_name)
    excluded = {
        "model",
        "name_prefix",
        "class_name",
        "dataset_name",
        "val_fraction",
        "conf",
        "fallback_conf",
        "crop_expand_scale",
    }
    cfg = {key: value for key, value in train_cfg.items() if key not in excluded}
    model.train(
        data=str(data_yaml),
        project=str(project_dir),
        name=run_name,
        **cfg,
    )


def predict_best_box(
    model_path: str | Path,
    image_source: str | Path | np.ndarray,
    conf: float,
    imgsz: int,
    device: str,
    class_name: str,
) -> BoxPrediction | None:
    detector = YOLOBoxDetector(model_path=model_path, class_name=class_name, device=device, imgsz=imgsz)
    return detector.predict_best(image_source=image_source, conf=conf)


def expand_box(
    box: BoxPrediction,
    image_width: int,
    image_height: int,
    scale: float,
) -> tuple[int, int, int, int]:
    cx = (box.x1 + box.x2) / 2.0
    cy = (box.y1 + box.y2) / 2.0
    width = max(2.0, box.width * scale)
    height = max(2.0, box.height * scale)
    x1 = max(0, int(round(cx - width / 2.0)))
    y1 = max(0, int(round(cy - height / 2.0)))
    x2 = min(image_width, int(round(cx + width / 2.0)))
    y2 = min(image_height, int(round(cy + height / 2.0)))
    x2 = max(x2, x1 + 1)
    y2 = max(y2, y1 + 1)
    return x1, y1, x2, y2


def latest_best_weights(project_dir: str | Path) -> Path | None:
    project_dir = Path(project_dir)
    candidates = sorted(project_dir.glob("*/weights/best.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None
