"""Bootstrap project bookkeeping files for the thesis pipeline."""

from __future__ import annotations

import argparse
import numpy as np

from laroc_chart.annotations import create_empty_chart_corners, create_empty_health_labels, create_image_index
from laroc_chart.io_utils import write_csv, write_lines
from laroc_chart.project import load_project_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    image_index = create_image_index(
        resolve_path(config, config["paths"]["raw_dataset_dir"]),
        config["project"]["image_extensions"],
    )
    write_csv(image_index, resolve_path(config, config["files"]["image_index"]))

    chart_corners_path = resolve_path(config, config["files"]["chart_corners"])
    if not chart_corners_path.exists():
        write_csv(create_empty_chart_corners(image_index), chart_corners_path)

    health_labels_path = resolve_path(config, config["files"]["health_labels"])
    if not health_labels_path.exists():
        write_csv(create_empty_health_labels(image_index), health_labels_path)

    proposal_path = resolve_path(config, config["files"]["chart_corner_proposals"])
    if not proposal_path.exists():
        write_csv(create_empty_chart_corners(image_index), proposal_path)

    seed_count = min(config["project"]["seed_mask_count"], len(image_index))
    indices = np.linspace(0, len(image_index) - 1, num=seed_count, dtype=int)
    seed_ids = image_index.iloc[np.unique(indices)]["image_id"].tolist()
    write_lines(seed_ids, resolve_path(config, config["files"]["seed_images"]))
    print(f"Bootstrapped project files for {len(image_index)} images. Seed set size: {len(seed_ids)}")


if __name__ == "__main__":
    main()
