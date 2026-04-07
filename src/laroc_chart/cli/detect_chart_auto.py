"""Automatically detect chart corners for the fully automatic box-based pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from laroc_chart.auto_box import chart_required_thresholds, chart_status, compute_chart_confidence
from laroc_chart.chart_detection import propose_chart_corners_for_image
from laroc_chart.box_detector import YOLOBoxDetector, expand_box, latest_best_weights
from laroc_chart.color_correction import compute_color_transform_from_image_rgb, load_image_rgb
from laroc_chart.io_utils import load_yaml, read_csv, write_csv
from laroc_chart.project import load_project_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--auto-box-config", default="configs/auto_box.yaml")
    parser.add_argument("--chart-detector-config", default="configs/chart_box_detector.yaml")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _try_chart_detector_fallback(
    image_path: str | Path,
    image_id: str,
    reference_paths: list[Path],
    detector: YOLOBoxDetector | None,
    detector_cfg: dict,
) -> dict[str, object] | None:
    if detector is None:
        return None
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        return None
    prediction = detector.predict_best(image_path, conf=float(detector_cfg["conf"]))
    if prediction is None:
        prediction = detector.predict_best(image_path, conf=float(detector_cfg["fallback_conf"]))
    if prediction is None:
        return None
    image_height, image_width = image_bgr.shape[:2]
    x1, y1, x2, y2 = expand_box(
        prediction,
        image_width=image_width,
        image_height=image_height,
        scale=float(detector_cfg["crop_expand_scale"]),
    )
    crop = image_bgr[y1:y2, x1:x2]
    proposal = propose_chart_corners_for_image(crop, reference_paths, image_id=image_id)
    if proposal is not None:
        for key in ("x_tl", "x_tr", "x_br", "x_bl"):
            proposal[key] = float(proposal[key]) + x1
        for key in ("y_tl", "y_tr", "y_br", "y_bl"):
            proposal[key] = float(proposal[key]) + y1
        proposal["source"] = f"detector_crop_{proposal['source']}"
        proposal["chart_detector_confidence"] = float(prediction.confidence)
        proposal["detector_min_conf"] = float(detector_cfg["fallback_conf"])
        proposal["detector_box_x1"] = float(prediction.x1)
        proposal["detector_box_y1"] = float(prediction.y1)
        proposal["detector_box_x2"] = float(prediction.x2)
        proposal["detector_box_y2"] = float(prediction.y2)
        return proposal
    return {
        "image_id": image_id,
        "x_tl": float(prediction.x1),
        "y_tl": float(prediction.y1),
        "x_tr": float(prediction.x2),
        "y_tr": float(prediction.y1),
        "x_br": float(prediction.x2),
        "y_br": float(prediction.y2),
        "x_bl": float(prediction.x1),
        "y_bl": float(prediction.y2),
        "source": "detector_box_axis",
        "verified": 0,
        "inliers": 0,
        "matches": 0,
        "template_id": "detector_box",
        "template_fraction": 0.25,
        "chart_detector_confidence": float(prediction.confidence),
        "detector_min_conf": float(detector_cfg["fallback_conf"]),
        "detector_box_x1": float(prediction.x1),
        "detector_box_y1": float(prediction.y1),
        "detector_box_x2": float(prediction.x2),
        "detector_box_y2": float(prediction.y2),
    }


def _proposal_overhang_ratio(proposal: dict[str, object], image_width: int, image_height: int) -> float:
    xs = [float(proposal[key]) for key in ("x_tl", "x_tr", "x_br", "x_bl")]
    ys = [float(proposal[key]) for key in ("y_tl", "y_tr", "y_br", "y_bl")]
    overhang_x = max(0.0, -min(xs), max(xs) - float(image_width))
    overhang_y = max(0.0, -min(ys), max(ys) - float(image_height))
    return float(max(overhang_x / max(float(image_width), 1.0), overhang_y / max(float(image_height), 1.0)))


def _assess_proposal_quality(
    image_rgb: np.ndarray,
    proposal: dict[str, object],
    swatches: pd.DataFrame,
    auto_cfg: dict,
    image_id: str,
) -> dict[str, object]:
    _, _, metrics = compute_color_transform_from_image_rgb(
        image_rgb=image_rgb,
        corners_row=pd.Series(proposal),
        swatch_table=swatches,
        canonical_size=int(auto_cfg["canonical_size"]),
        min_visible_fraction=float(auto_cfg.get("swatch_min_visible_fraction", 0.60)),
        min_visible_swatches=int(auto_cfg.get("color_min_visible_swatches", 4)),
        nonblack_threshold=float(auto_cfg.get("swatch_nonblack_threshold", 0.02)),
        delta_e_outlier_threshold=float(auto_cfg.get("color_outlier_delta_e", 18.0)),
        image_id=image_id,
    )
    overhang_ratio = _proposal_overhang_ratio(proposal, image_rgb.shape[1], image_rgb.shape[0])
    max_delta_e_after = float(auto_cfg.get("chart_quality_max_delta_e_after", 10.0))
    min_improvement = float(auto_cfg.get("chart_quality_min_improvement", 1.0))
    max_overhang_ratio = float(auto_cfg.get("chart_quality_max_overhang_ratio", 0.02))
    improvement = float(metrics["delta_e_improvement"])
    quality_score = float(metrics["delta_e_mean_after"])
    quality_score += max(0.0, float(metrics["delta_e_mean_after"]) - max_delta_e_after)
    quality_score += max(0.0, min_improvement - improvement) * 5.0
    quality_score += max(0.0, overhang_ratio - max_overhang_ratio) * 200.0
    quality_ok = (
        float(metrics["delta_e_mean_after"]) <= max_delta_e_after
        and improvement >= min_improvement
        and overhang_ratio <= max_overhang_ratio
    )
    return {
        **metrics,
        "chart_overhang_ratio": overhang_ratio,
        "chart_quality_score": quality_score,
        "chart_quality_ok": int(quality_ok),
    }


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    auto_cfg = load_yaml(args.auto_box_config)
    detector_cfg = load_yaml(args.chart_detector_config)
    image_index = read_csv(resolve_path(config, config["files"]["image_index"]))
    if args.limit is not None:
        image_index = image_index.head(args.limit).copy()
    reference_paths = [resolve_path(config, ref_path) for ref_path in auto_cfg["chart_reference_paths"]]
    swatches = read_csv(resolve_path(config, config["files"]["chart_reference"]))
    detector_project_dir = resolve_path(config, config["paths"]["models_dir"]) / detector_cfg["dataset_name"]
    detector_weights = latest_best_weights(detector_project_dir)
    detector = None
    if detector_weights is not None:
        detector = YOLOBoxDetector(
            model_path=detector_weights,
            class_name=str(detector_cfg["class_name"]),
            device=str(detector_cfg["device"]),
            imgsz=int(detector_cfg["imgsz"]),
        )
    rows: list[dict[str, object]] = []
    for row in image_index.itertuples(index=False):
        image_rgb = load_image_rgb(row.file_path)
        proposal = propose_chart_corners_for_image(row.file_path, reference_paths)
        proposal_quality: dict[str, object] | None = None
        if proposal is not None:
            proposal_quality = _assess_proposal_quality(image_rgb, proposal, swatches, auto_cfg, row.image_id)
            proposal.update(proposal_quality)
        fallback_proposal = None
        fallback_quality = None
        needs_fallback = proposal is None
        if proposal is not None:
            status, _ = chart_status(proposal, int(auto_cfg["chart_min_inliers"]), int(auto_cfg["chart_min_matches"]))
            needs_fallback = status != "chart_detected" or not bool(proposal.get("chart_quality_ok", 0))
        if needs_fallback:
            fallback_proposal = _try_chart_detector_fallback(row.file_path, row.image_id, reference_paths, detector, detector_cfg)
            if fallback_proposal is not None:
                fallback_quality = _assess_proposal_quality(image_rgb, fallback_proposal, swatches, auto_cfg, row.image_id)
                fallback_proposal.update(fallback_quality)
        if fallback_proposal is not None:
            margin = float(auto_cfg.get("chart_fallback_quality_margin", 0.5))
            if proposal is None or float(fallback_proposal["chart_quality_score"]) + margin < float(proposal["chart_quality_score"]):
                proposal = fallback_proposal
        if proposal is None:
            rows.append(
                {
                    "image_id": row.image_id,
                    "status": "chart_detection_failed",
                    "failure_status": "chart_detection_failed",
                    "chart_confidence": 0.0,
                    "inliers": 0,
                    "matches": 0,
                }
            )
            continue
        required_inliers, required_matches = chart_required_thresholds(proposal, int(auto_cfg["chart_min_inliers"]), int(auto_cfg["chart_min_matches"]))
        status, _ = chart_status(proposal, int(auto_cfg["chart_min_inliers"]), int(auto_cfg["chart_min_matches"]))
        if status != "chart_detected" and bool(proposal.get("chart_quality_ok", 0)):
            status = "chart_detected"
        chart_confidence = (
            float(proposal.get("chart_detector_confidence", 0.0))
            if str(proposal.get("source", "")).startswith("detector_")
            else compute_chart_confidence(
                proposal.get("inliers", 0),
                proposal.get("matches", 0),
                required_inliers,
                required_matches,
            )
        )
        rows.append(
            {
                "image_id": row.image_id,
                **{key: value for key, value in proposal.items() if not key.startswith("_")},
                "status": status,
                "failure_status": "" if status == "chart_detected" else "chart_detection_failed",
                "chart_confidence": chart_confidence,
                "required_inliers": required_inliers,
                "required_matches": required_matches,
            }
        )
    df = pd.DataFrame(rows).sort_values("image_id")
    write_csv(df, resolve_path(config, config["files"]["auto_chart_detections"]))
    success_count = int((df["status"] == "chart_detected").sum())
    print(f"Saved automatic chart detections for {len(df)} images. Success: {success_count}.")


if __name__ == "__main__":
    main()
