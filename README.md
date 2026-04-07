# Coral Bleaching Severity Pipeline

![Lint](https://github.com/6672018021-dev/coral-bleaching-severity-pipeline/actions/workflows/lint.yml/badge.svg)

Automatic chart-referenced coral bleaching severity measurement from underwater photographs using the CoralWatch Coral Health Chart.

## Overview

This repository contains an end-to-end pipeline for estimating coral bleaching severity from raw underwater images. The workflow uses an in-scene Coral Health Chart for color correction, detects the target coral colony automatically, and maps coral pixels into CoralWatch hue and score categories.

The current mainline release includes:

- chart detection with feature matching and geometric validation
- chart-guided color correction
- dual-backend coral detection with Grounding DINO and YOLO-World
- ROI extraction with optional segmentation support
- CIELAB-based hue and score estimation with uncertainty metrics
- evaluation summaries, benchmark outputs, and thesis figures

## Visual Reference

Coral Health Chart used as the in-scene color reference:

<p align="center">
  <img src="coral_health_chart/coral_health_chart.png" alt="CoralWatch Coral Health Chart" width="360">
</p>

Representative raw underwater images from the 100-image input dataset:

<p align="center">
  <img src="thesis_assets/auto_box/raw_dataset_overview.png" alt="Representative raw underwater images from the dataset" width="780">
</p>

## Repository Layout

- `src/laroc_chart/` — core Python package
- `configs/` — pipeline and backend configuration files
- `annotations/` — CSV metadata, chart reference table, and expert labels
- `coral_health_chart/` — chart reference images used by the pipeline
- `reports/` — canonical predictions, benchmark summaries, and evaluation outputs
- `thesis_assets/` — figures and methodology documents used in the thesis

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Running the Pipeline

Build the local metadata files:

```bash
python3 -m laroc_chart.cli.bootstrap
python3 -m laroc_chart.cli.build_chart_reference
```

Run the two main detection backends:

```bash
python3 -m laroc_chart.cli.detect_chart_auto
python3 -m laroc_chart.cli.run_auto_box_pipeline --backend grounding_dino
python3 -m laroc_chart.cli.run_auto_box_pipeline --backend yolo_world
```

Run evaluation and asset generation:

```bash
python3 -m laroc_chart.cli.evaluate_auto_box_pipeline
python3 -m laroc_chart.cli.generate_auto_box_assets
```

Run the full workflow with timestamped archives:

```bash
python3 -m laroc_chart.cli.run_full_pipeline
```

## Data and Model Files

Raw images are not included in version control. Place JPEG files in `raw_dataset/` before running `bootstrap`.

Generated intermediates are written under `processed/`, and local detector weights are written under `models/`. Both directories are git-ignored.

The committed annotation files include:

- `annotations/chart_reference.csv` — 24 CoralWatch swatches with RGB and CIELAB values
- `annotations/image_index.csv` — image registry for the 100-image dataset
- `annotations/health_labels.csv` — expert labels for the 20-image evaluation subset

## Key Outputs

- `reports/auto_chart_detections.csv`
- `reports/auto_box_predictions_grounding_dino.csv`
- `reports/auto_box_predictions_yolo_world.csv`
- `reports/auto_box_predictions_ensemble.csv`
- `reports/color_correction_metrics.csv`
- `reports/metrics_summary.csv`
- `reports/benchmark_summary_20260406_141356.md`

## Citation

```bibtex
@misc{sangrat2026coral,
  author       = {Chawaphak Sangrat},
  title        = {Coral Bleaching Severity Pipeline},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/6672018021-dev/coral-bleaching-severity-pipeline}
}
```

## Contact

Chawaphak Sangrat — `6672018021@student.chula.ac.th`

## License

This project is released under the [MIT License](LICENSE).
