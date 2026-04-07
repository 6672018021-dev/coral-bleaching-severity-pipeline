"""Evaluate the fully automatic box-based pipeline without human health GT."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from laroc_chart.color_correction import load_image_rgb
from laroc_chart.io_utils import load_yaml, read_csv, write_csv
from laroc_chart.no_gt_evaluation import (
    compare_backends,
    evaluate_monotonicity,
    evaluate_repeatability,
    load_corrected_rgb,
    summarize_coverage,
    summarize_robustness,
)
from laroc_chart.project import load_project_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--auto-box-config", default="configs/auto_box.yaml")
    parser.add_argument("--eval-config", default="configs/no_gt_evaluation.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    auto_cfg = load_yaml(args.auto_box_config)
    eval_cfg = load_yaml(args.eval_config)
    image_index = read_csv(resolve_path(config, config["files"]["image_index"]))
    chart_df = read_csv(resolve_path(config, config["files"]["auto_chart_detections"]))
    swatches = read_csv(resolve_path(config, config["files"]["chart_reference"]))
    corrected_dir = resolve_path(config, config["paths"]["auto_box_corrected_dir"])

    grounding = read_csv(resolve_path(config, config["files"]["auto_box_predictions_grounding_dino"]))
    yolo = read_csv(resolve_path(config, config["files"]["auto_box_predictions_yolo_world"]))

    image_lookup = image_index.set_index("image_id")
    all_image_ids = set(grounding["image_id"].astype(str)) | set(yolo["image_id"].astype(str))
    print(f"Loading {len(all_image_ids)} images into cache...")
    image_cache: dict[str, dict[str, np.ndarray]] = {}
    for image_id in sorted(all_image_ids):
        image_cache[image_id] = {
            "corrected": load_corrected_rgb(corrected_dir, image_id),
            "raw": load_image_rgb(image_lookup.loc[image_id]["file_path"]),
        }
    print("Image cache ready.")

    coverage_rows = [
        summarize_coverage(chart_df, grounding, "grounding_dino"),
        summarize_coverage(chart_df, yolo, "yolo_world"),
    ]
    coverage_df = pd.DataFrame(coverage_rows)

    perturb_grounding, summary_grounding = evaluate_repeatability(
        grounding,
        image_index,
        swatches,
        auto_cfg,
        eval_cfg,
        corrected_dir,
        progress_label="grounding_dino",
        image_cache=image_cache,
    )
    perturb_yolo, summary_yolo = evaluate_repeatability(
        yolo,
        image_index,
        swatches,
        auto_cfg,
        eval_cfg,
        corrected_dir,
        progress_label="yolo_world",
        image_cache=image_cache,
    )
    perturbations_df = pd.concat([perturb_grounding, perturb_yolo], ignore_index=True) if not perturb_grounding.empty or not perturb_yolo.empty else pd.DataFrame()

    mono_grounding = evaluate_monotonicity(
        grounding,
        swatches,
        auto_cfg,
        eval_cfg,
        corrected_dir,
        progress_label="grounding_dino",
        image_cache=image_cache,
    )
    mono_yolo = evaluate_monotonicity(
        yolo,
        swatches,
        auto_cfg,
        eval_cfg,
        corrected_dir,
        progress_label="yolo_world",
        image_cache=image_cache,
    )
    monotonicity_df = pd.concat([mono_grounding, mono_yolo], ignore_index=True) if not mono_grounding.empty or not mono_yolo.empty else pd.DataFrame()

    robustness_df = summarize_robustness(
        pd.concat([summary_grounding, summary_yolo], ignore_index=True) if not summary_grounding.empty or not summary_yolo.empty else pd.DataFrame(columns=["backend"]),
        monotonicity_df if not monotonicity_df.empty else pd.DataFrame(columns=["backend"]),
    )
    comparison_df = compare_backends(grounding, yolo)

    write_csv(coverage_df, resolve_path(config, config["files"]["auto_box_coverage_summary"]))
    write_csv(perturbations_df, resolve_path(config, config["files"]["auto_box_perturbations"]))
    write_csv(monotonicity_df, resolve_path(config, config["files"]["auto_box_monotonicity"]))
    write_csv(robustness_df, resolve_path(config, config["files"]["auto_box_robustness_summary"]))
    write_csv(comparison_df, resolve_path(config, config["files"]["auto_box_backend_comparison"]))
    print("Saved auto-box coverage, robustness, monotonicity, and backend comparison reports.")


if __name__ == "__main__":
    main()
