"""Train a lightweight coral box detector from pseudo labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from laroc_chart.box_detector import (
    export_detection_dataset,
    latest_best_weights,
    predict_best_box,
    train_yolo_box_detector,
)
from laroc_chart.auto_box import box_iou
from laroc_chart.io_utils import load_yaml, read_csv, write_csv
from laroc_chart.project import load_project_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--detector-config", default="configs/coral_box_detector.yaml")
    return parser.parse_args()


def _combine_boxes(yolo_world: pd.DataFrame, grounding: pd.DataFrame) -> pd.DataFrame:
    yolo_world = yolo_world[yolo_world["status"] == "success"].copy()
    grounding = grounding[grounding["status"] == "success"].copy()
    yolo_world["priority"] = 0
    grounding["priority"] = 1
    merged = yolo_world.merge(
        grounding,
        on="image_id",
        how="outer",
        suffixes=("_yolo", "_ground"),
    )
    rows = []
    for row in merged.itertuples(index=False):
        if pd.notna(getattr(row, "selected_box_x1_yolo", np.nan)):
            if pd.notna(getattr(row, "selected_box_x1_ground", np.nan)):
                iou = box_iou(
                    (
                        row.selected_box_x1_yolo,
                        row.selected_box_y1_yolo,
                        row.selected_box_x2_yolo,
                        row.selected_box_y2_yolo,
                    ),
                    (
                        row.selected_box_x1_ground,
                        row.selected_box_y1_ground,
                        row.selected_box_x2_ground,
                        row.selected_box_y2_ground,
                    ),
                )
                if iou >= 0.15:
                    x1 = float((row.selected_box_x1_yolo + row.selected_box_x1_ground) / 2.0)
                    y1 = float((row.selected_box_y1_yolo + row.selected_box_y1_ground) / 2.0)
                    x2 = float((row.selected_box_x2_yolo + row.selected_box_x2_ground) / 2.0)
                    y2 = float((row.selected_box_y2_yolo + row.selected_box_y2_ground) / 2.0)
                    source = "avg_yolo_ground"
                else:
                    x1 = float(row.selected_box_x1_yolo)
                    y1 = float(row.selected_box_y1_yolo)
                    x2 = float(row.selected_box_x2_yolo)
                    y2 = float(row.selected_box_y2_yolo)
                    source = "yolo_world"
            else:
                x1 = float(row.selected_box_x1_yolo)
                y1 = float(row.selected_box_y1_yolo)
                x2 = float(row.selected_box_x2_yolo)
                y2 = float(row.selected_box_y2_yolo)
                source = "yolo_world"
        else:
            x1 = float(row.selected_box_x1_ground)
            y1 = float(row.selected_box_y1_ground)
            x2 = float(row.selected_box_x2_ground)
            y2 = float(row.selected_box_y2_ground)
            source = "grounding_dino"
        rows.append({"image_id": row.image_id, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "label_source": source})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    det_cfg = load_yaml(args.detector_config)
    image_index = read_csv(resolve_path(config, config["files"]["image_index"]))
    yolo_world = read_csv(resolve_path(config, config["files"]["auto_box_predictions_yolo_world"]))
    grounding = read_csv(resolve_path(config, config["files"]["auto_box_predictions_grounding_dino"]))
    labels = _combine_boxes(yolo_world, grounding)
    labels = image_index.merge(labels, on="image_id", how="inner")
    labels["file_path"] = labels["image_id"].map(
        lambda image_id: str(resolve_path(config, config["paths"]["auto_box_corrected_dir"]) / f"{image_id}.png")
    )
    labels = labels[labels["file_path"].map(lambda value: Path(value).exists())].copy()

    dataset_root = resolve_path(config, config["paths"]["detector_datasets_dir"]) / det_cfg["dataset_name"]
    data_yaml = export_detection_dataset(labels, dataset_root, det_cfg["class_name"], val_fraction=float(det_cfg["val_fraction"]))
    project_dir = resolve_path(config, config["paths"]["models_dir"]) / det_cfg["dataset_name"]
    run_name = f"{det_cfg['name_prefix']}_pseudo"
    train_yolo_box_detector(data_yaml, det_cfg["model"], det_cfg, run_name, project_dir)

    best_weights = latest_best_weights(project_dir)
    if best_weights is None:
        raise RuntimeError("Coral box detector training finished without best.pt.")

    predictions = []
    for row in labels.itertuples(index=False):
        prediction = predict_best_box(
            model_path=best_weights,
            image_source=row.file_path,
            conf=float(det_cfg["conf"]),
            imgsz=int(det_cfg["imgsz"]),
            device=str(det_cfg["device"]),
            class_name=str(det_cfg["class_name"]),
        )
        predictions.append(
            {
                "image_id": row.image_id,
                "status": "detected" if prediction is not None else "failed",
                "detector_confidence": float(prediction.confidence) if prediction is not None else 0.0,
                "x1": float(prediction.x1) if prediction is not None else None,
                "y1": float(prediction.y1) if prediction is not None else None,
                "x2": float(prediction.x2) if prediction is not None else None,
                "y2": float(prediction.y2) if prediction is not None else None,
                "model_path": str(best_weights),
            }
        )
    write_csv(pd.DataFrame(predictions), resolve_path(config, config["files"]["coral_box_detector_predictions"]))
    print(f"Saved coral box detector predictions for {len(predictions)} images using {best_weights}.")


if __name__ == "__main__":
    main()
