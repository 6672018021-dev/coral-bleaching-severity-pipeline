"""YOLO segmentation helpers."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml


def mask_to_yolo_segments(mask: np.ndarray) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments = []
    for contour in contours:
        if contour.shape[0] < 3:
            continue
        contour = contour.squeeze(1)
        segments.append(contour.astype(np.float32))
    return segments


def write_yolo_label(mask_path: str | Path, label_path: str | Path, width: int, height: int) -> bool:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Unable to read mask {mask_path}.")
    segments = mask_to_yolo_segments(mask)
    Path(label_path).parent.mkdir(parents=True, exist_ok=True)
    if not segments:
        Path(label_path).write_text("", encoding="utf-8")
        return False
    lines = []
    for segment in segments:
        normalized = segment.copy()
        normalized[:, 0] /= width
        normalized[:, 1] /= height
        flattened = " ".join(f"{value:.6f}" for value in normalized.reshape(-1))
        lines.append(f"0 {flattened}")
    Path(label_path).write_text("\n".join(lines), encoding="utf-8")
    return True


def build_yolo_dataset_yaml(dataset_root: str | Path, output_path: str | Path) -> None:
    dataset_root = Path(dataset_root)
    data = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "target_coral"},
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(output_path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def train_yolo_seg(data_yaml: str | Path, model_name: str, config: dict, run_name: str, project_dir: str | Path, train_cfg: dict | None = None) -> None:
    from ultralytics import YOLO

    model = YOLO(model_name)
    merged_cfg = dict(config.get("yolo", {}))
    if train_cfg:
        merged_cfg.update({key: value for key, value in train_cfg.items() if key not in {"model", "name_prefix"}})
    model.train(
        data=str(data_yaml),
        project=str(project_dir),
        name=run_name,
        **merged_cfg,
    )


@lru_cache(maxsize=8)
def _load_yolo_model(model_path: str):
    from ultralytics import YOLO

    return YOLO(model_path)


def predict_mask(model_path: str | Path, image_path: str | Path, conf: float = 0.01) -> np.ndarray | None:
    model = _load_yolo_model(str(Path(model_path)))
    result = model.predict(source=str(image_path), conf=conf, verbose=False)[0]
    if result.masks is None or len(result.masks.data) == 0:
        return None
    masks = result.masks.data.cpu().numpy()
    areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
    best_index = int(np.argmax(areas))
    best_mask = (masks[best_index] > 0.5).astype(np.uint8) * 255
    orig_h, orig_w = result.orig_shape
    if best_mask.shape != (orig_h, orig_w):
        best_mask = cv2.resize(best_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return best_mask


def predict_mask_from_array(
    model_path: str | Path,
    image_bgr: np.ndarray,
    conf: float = 0.01,
    device: str = "cpu",
) -> np.ndarray | None:
    """Run YOLO segmentation on an in-memory BGR image and return the largest mask."""
    model = _load_yolo_model(str(Path(model_path)))
    result = model.predict(source=image_bgr, conf=conf, device=device, verbose=False)[0]
    if result.masks is None or len(result.masks.data) == 0:
        return None
    masks = result.masks.data.cpu().numpy()
    areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
    best_index = int(np.argmax(areas))
    best_mask = (masks[best_index] > 0.5).astype(np.uint8) * 255
    orig_h, orig_w = result.orig_shape
    if best_mask.shape != (orig_h, orig_w):
        best_mask = cv2.resize(best_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return best_mask
