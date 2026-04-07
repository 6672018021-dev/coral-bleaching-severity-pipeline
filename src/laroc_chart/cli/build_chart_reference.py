"""Extract CoralWatch swatch reference colors from the provided chart image."""

from __future__ import annotations

import argparse

from laroc_chart.chart_reference import extract_reference_swatch_table, save_reference_preview
from laroc_chart.io_utils import write_csv
from laroc_chart.project import load_project_config, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    swatch_table = extract_reference_swatch_table(
        resolve_path(config, config["chart"]["color_reference"]),
        canonical_size=config["chart"]["canonical_size"],
        grid_size=config["chart"]["grid_size"],
        sample_margin=config["chart"]["sample_margin"],
    )
    write_csv(swatch_table, resolve_path(config, config["files"]["chart_reference"]))
    save_reference_preview(
        resolve_path(config, config["chart"]["color_reference"]),
        resolve_path(config, config["files"]["chart_reference_preview"]),
        swatch_table,
        config["chart"]["canonical_size"],
    )
    print(f"Saved chart reference for {len(swatch_table)} swatches.")


if __name__ == "__main__":
    main()
