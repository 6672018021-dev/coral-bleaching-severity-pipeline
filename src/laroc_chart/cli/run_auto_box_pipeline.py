"""Run the fully automatic box-based coral pipeline for one detection backend."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from laroc_chart.auto_box_pipeline import detect_and_measure_image, detect_and_measure_image_ensemble, ensure_corrected_image
from laroc_chart.box_detector import YOLOBoxDetector, latest_best_weights
from laroc_chart.io_utils import load_yaml, read_csv, write_csv
from laroc_chart.open_vocab_detectors import load_open_vocab_detector
from laroc_chart.project import load_project_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--auto-box-config", default="configs/auto_box.yaml")
    parser.add_argument("--backend", choices=["grounding_dino", "yolo_world", "ensemble"], required=True)
    parser.add_argument("--backend-config", default=None)
    parser.add_argument("--coral-detector-config", default="configs/coral_box_detector.yaml")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def backend_config_path(backend: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    return f"configs/{backend}.yaml"


def prediction_output_path(config: dict, backend: str) -> Path:
    key = f"auto_box_predictions_{backend}"
    return resolve_path(config, config["files"][key])


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    auto_cfg = load_yaml(args.auto_box_config)
    coral_detector_cfg = load_yaml(args.coral_detector_config)

    is_ensemble = args.backend == "ensemble"
    if is_ensemble:
        dino_cfg = load_yaml("configs/grounding_dino.yaml")
        yolo_cfg = load_yaml("configs/yolo_world.yaml")
        detector_a = load_open_vocab_detector("grounding_dino", dino_cfg)
        detector_b = load_open_vocab_detector("yolo_world", yolo_cfg)
        detector = None
    else:
        backend_cfg = load_yaml(backend_config_path(args.backend, args.backend_config))
        detector = load_open_vocab_detector(args.backend, backend_cfg)
    coral_detector_weights = latest_best_weights(resolve_path(config, config["paths"]["models_dir"]) / coral_detector_cfg["dataset_name"])
    coral_detector = (
        YOLOBoxDetector(
            model_path=coral_detector_weights,
            class_name=str(coral_detector_cfg["class_name"]),
            device=str(coral_detector_cfg["device"]),
            imgsz=int(coral_detector_cfg["imgsz"]),
        )
        if coral_detector_weights is not None
        else None
    )
    image_index = read_csv(resolve_path(config, config["files"]["image_index"]))
    if args.limit is not None:
        image_index = image_index.head(args.limit).copy()
    chart_df = read_csv(resolve_path(config, config["files"]["auto_chart_detections"]))
    swatches = read_csv(resolve_path(config, config["files"]["chart_reference"]))
    corrected_dir = resolve_path(config, config["paths"]["auto_box_corrected_dir"])
    rectified_dir = resolve_path(config, config["paths"]["auto_box_rectified_dir"])

    chart_lookup = chart_df.set_index("image_id")
    rows: list[dict[str, object]] = []
    correction_rows: list[dict[str, object]] = []
    for image_row in image_index.itertuples(index=False):
        if image_row.image_id not in chart_lookup.index:
            rows.append({"image_id": image_row.image_id, "backend": args.backend, "status": "chart_detection_failed", "failure_status": "chart_detection_failed"})
            continue
        chart_row = chart_lookup.loc[image_row.image_id]
        if isinstance(chart_row, pd.DataFrame):
            chart_row = chart_row.iloc[0]
        chart_row_dict = chart_row.to_dict()
        if chart_row_dict.get("status") != "chart_detected":
            rows.append(
                {
                    "image_id": image_row.image_id,
                    "backend": args.backend,
                    "status": "chart_detection_failed",
                    "failure_status": "chart_detection_failed",
                    "chart_confidence": chart_row_dict.get("chart_confidence", 0.0),
                    "chart_inliers": chart_row_dict.get("inliers", 0),
                    "chart_matches": chart_row_dict.get("matches", 0),
                }
            )
            continue
        corrected_rgb, correction_metrics = ensure_corrected_image(
            image_row=image_row._asdict(),
            chart_row=chart_row_dict,
            swatch_table=swatches,
            shared_cfg=auto_cfg,
            corrected_dir=corrected_dir,
            rectified_dir=rectified_dir,
        )
        correction_rows.append(dict(correction_metrics))
        seg_model = auto_cfg.get("seg_model_path")
        if seg_model and not Path(seg_model).exists():
            seg_model = None
        if is_ensemble:
            result = detect_and_measure_image_ensemble(
                image_row=image_row._asdict(),
                chart_row=chart_row_dict,
                corrected_rgb=corrected_rgb,
                correction_metrics=correction_metrics,
                detector_a=detector_a,
                detector_b=detector_b,
                swatch_table=swatches,
                shared_cfg=auto_cfg,
                fallback_box_detector=coral_detector,
                fallback_box_conf=float(coral_detector_cfg["fallback_conf"]),
                seg_model_path=seg_model,
                seg_conf=float(auto_cfg.get("seg_conf", 0.01)),
                seg_device=str(auto_cfg.get("seg_device", "cpu")),
                ensemble_iou_threshold=float(auto_cfg.get("ensemble_iou_threshold", 0.3)),
            )
        else:
            result = detect_and_measure_image(
                image_row=image_row._asdict(),
                chart_row=chart_row_dict,
                corrected_rgb=corrected_rgb,
                correction_metrics=correction_metrics,
                detector=detector,
                backend=args.backend,
                swatch_table=swatches,
                shared_cfg=auto_cfg,
                fallback_box_detector=coral_detector,
                fallback_box_conf=float(coral_detector_cfg["fallback_conf"]),
                seg_model_path=seg_model,
                seg_conf=float(auto_cfg.get("seg_conf", 0.01)),
                seg_device=str(auto_cfg.get("seg_device", "cpu")),
            )
        rows.append(result)

    output_path = prediction_output_path(config, args.backend)
    write_csv(pd.DataFrame(rows).sort_values("image_id"), output_path)
    color_metrics_key = config["files"].get("color_correction_metrics")
    if color_metrics_key and correction_rows:
        metrics_df = pd.DataFrame(correction_rows).drop_duplicates(subset=["image_id"]).sort_values("image_id")
        write_csv(metrics_df, resolve_path(config, color_metrics_key))
    print(f"Saved auto-box predictions for backend={args.backend} to {output_path}.")


if __name__ == "__main__":
    main()
