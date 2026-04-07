"""Open-vocabulary coral detection backends for the fully automatic box-based pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image


def resolve_torch_device(preferred: str | None = None) -> str:
    preferred = (preferred or "cpu").lower()
    if preferred == "mps" and torch.backends.mps.is_available():
        return "mps"
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass(frozen=True)
class DetectionCandidate:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "area": self.area,
            "center_x": self.center[0],
            "center_y": self.center[1],
        }


class GroundingDinoDetector:
    """Hugging Face Grounding DINO adapter."""

    def __init__(self, config: dict) -> None:
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Grounding DINO requires the 'transformers' package.") from exc

        self.device = resolve_torch_device(config.get("device"))
        self.prompt = config["prompt"]
        self.box_threshold = float(config["box_threshold"])
        self.text_threshold = float(config["text_threshold"])
        self.max_candidates = int(config.get("max_candidates", 20))
        self.model_id = str(config["model_id"])
        self.use_fast = bool(config.get("use_fast", False))
        self.processor = AutoProcessor.from_pretrained(self.model_id, use_fast=self.use_fast)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()

    def detect(self, image_rgb: np.ndarray) -> list[DetectionCandidate]:
        pil_image = Image.fromarray(image_rgb.astype(np.uint8))
        inputs = self.processor(images=pil_image, text=self.prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs)
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[pil_image.size[::-1]],
        )[0]
        boxes = results["boxes"].detach().cpu().numpy() if "boxes" in results else np.empty((0, 4), dtype=float)
        scores = results["scores"].detach().cpu().numpy() if "scores" in results else np.empty((0,), dtype=float)
        labels = results.get("text_labels") or results.get("labels") or []
        candidates: list[DetectionCandidate] = []
        for index, box in enumerate(boxes[: self.max_candidates]):
            label = str(labels[index]) if index < len(labels) else "coral"
            candidates.append(
                DetectionCandidate(
                    label=label,
                    confidence=float(scores[index]),
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )
            )
        return candidates


class YOLOWorldDetector:
    """Ultralytics YOLO-World adapter."""

    def __init__(self, config: dict) -> None:
        from ultralytics import YOLOWorld

        self.device = resolve_torch_device(config.get("device"))
        self.score_threshold = float(config["score_threshold"])
        self.fallback_thresholds = [float(value) for value in config.get("fallback_thresholds", [])]
        self.max_candidates = int(config.get("max_candidates", 20))
        self.imgsz = int(config.get("imgsz", 1280))
        self.model_name = str(config["model"])
        self.vocabulary = list(config["vocabulary"])
        self.model = YOLOWorld(self.model_name)
        self.model.set_classes(self.vocabulary)

    def _predict(self, image_rgb: np.ndarray, conf: float, device: str):
        return self.model.predict(
            source=image_rgb,
            conf=conf,
            imgsz=self.imgsz,
            device=device,
            verbose=False,
        )[0]

    def detect(self, image_rgb: np.ndarray) -> list[DetectionCandidate]:
        thresholds = [self.score_threshold] + [threshold for threshold in self.fallback_thresholds if threshold < self.score_threshold]
        result = None
        for threshold in thresholds:
            try:
                result = self._predict(image_rgb, conf=threshold, device=self.device)
            except TypeError:
                if self.device == "mps":
                    result = self._predict(image_rgb, conf=threshold, device="cpu")
                else:
                    raise
            except RuntimeError as exc:
                if self.device == "mps" and "MPS" in str(exc):
                    result = self._predict(image_rgb, conf=threshold, device="cpu")
                else:
                    raise
            if result.boxes is not None and len(result.boxes) > 0:
                break
        if result is None:
            return []
        if result.boxes is None or len(result.boxes) == 0:
            return []
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        names = result.names
        candidates: list[DetectionCandidate] = []
        for index, box in enumerate(boxes[: self.max_candidates]):
            class_id = int(classes[index]) if index < len(classes) else 0
            label = str(names[class_id]) if class_id in names else self.vocabulary[min(class_id, len(self.vocabulary) - 1)]
            candidates.append(
                DetectionCandidate(
                    label=label,
                    confidence=float(scores[index]),
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )
            )
        return candidates


def load_open_vocab_detector(backend: str, config: dict):
    backend = backend.lower()
    if backend == "grounding_dino":
        return GroundingDinoDetector(config)
    if backend == "yolo_world":
        return YOLOWorldDetector(config)
    raise ValueError(f"Unsupported detector backend '{backend}'.")
