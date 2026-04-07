"""Generate thesis visuals for the fully automatic box-based pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from laroc_chart.project import load_project_config, resolve_path

BACKEND_COLORS = {"grounding_dino": "#355C7D", "yolo_world": "#D1495B"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--eval-config", default="configs/no_gt_evaluation.yaml")
    return parser.parse_args()


def _load_corrected(corrected_dir: Path, image_id: str) -> np.ndarray | None:
    image = cv2.imread(str(corrected_dir / f"{image_id}.png"), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _draw_boxes(image_rgb: np.ndarray, row: pd.Series) -> np.ndarray:
    canvas = image_rgb.copy()
    chart = np.array(
        [
            [row["chart_x_tl"], row["chart_y_tl"]],
            [row["chart_x_tr"], row["chart_y_tr"]],
            [row["chart_x_br"], row["chart_y_br"]],
            [row["chart_x_bl"], row["chart_y_bl"]],
        ],
        dtype=np.int32,
    )
    cv2.polylines(canvas, [chart], isClosed=True, color=(66, 245, 173), thickness=6)
    cv2.rectangle(canvas, (int(row["selected_box_x1"]), int(row["selected_box_y1"])), (int(row["selected_box_x2"]), int(row["selected_box_y2"])), (255, 196, 61), 6)
    cv2.rectangle(canvas, (int(row["inner_roi_x1"]), int(row["inner_roi_y1"])), (int(row["inner_roi_x2"]), int(row["inner_roi_y2"])), (255, 92, 92), 5)
    return canvas


def _coverage_waterfall(coverage: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 6.5))
    stages = ["total_images", "chart_detected_count", "coral_detected_count", "full_pipeline_success_count"]
    labels = ["All Images", "Chart OK", "Coral Box OK", "Final Output"]
    positions = np.arange(len(stages))
    width = 0.34
    for offset, backend in zip([-width / 2, width / 2], coverage["backend"], strict=False):
        row = coverage[coverage["backend"] == backend].iloc[0]
        values = [row[stage] for stage in stages]
        ax.bar(positions + offset, values, width=width, label=backend, color=BACKEND_COLORS.get(backend, "#555555"))
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Image Count")
    ax.set_title("Auto-Box Coverage Waterfall")
    ax.legend()
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _backend_dashboard(coverage: pd.DataFrame, robustness: pd.DataFrame, comparison: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    coverage_plot = coverage.set_index("backend")[["full_pipeline_success_rate", "mean_runtime_seconds"]]
    coverage_plot["full_pipeline_success_rate"].plot(kind="bar", ax=axes[0, 0], color=[BACKEND_COLORS.get(idx, "#777777") for idx in coverage_plot.index])
    axes[0, 0].set_title("Full Pipeline Success Rate")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].grid(axis="y", alpha=0.22)

    coverage_plot["mean_runtime_seconds"].plot(kind="bar", ax=axes[0, 1], color=[BACKEND_COLORS.get(idx, "#777777") for idx in coverage_plot.index])
    axes[0, 1].set_title("Mean Runtime per Image")
    axes[0, 1].grid(axis="y", alpha=0.22)

    robustness_plot = robustness.set_index("backend")[["mean_score_std", "mean_hue_agreement_rate"]]
    robustness_plot["mean_score_std"].plot(kind="bar", ax=axes[1, 0], color=[BACKEND_COLORS.get(idx, "#777777") for idx in robustness_plot.index])
    axes[1, 0].set_title("Mean Score Std Across Perturbations")
    axes[1, 0].grid(axis="y", alpha=0.22)

    axes[1, 1].axis("off")
    summary = comparison.iloc[0].to_dict() if not comparison.empty else {}
    lines = [
        "Backend Comparison",
        f"Shared success images: {int(summary.get('shared_success_count', 0) or 0)}",
        f"Mean box IoU: {summary.get('box_iou_mean', np.nan):.3f}",
        f"Hue agreement: {summary.get('hue_agreement_rate', np.nan):.3f}",
        f"Category agreement: {summary.get('category_agreement_rate', np.nan):.3f}",
        f"Mean score abs diff: {summary.get('score_abs_diff_mean', np.nan):.3f}",
        f"Mean severity abs diff: {summary.get('severity_abs_diff_mean', np.nan):.3f}",
    ]
    axes[1, 1].text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=12, family="monospace")
    fig.suptitle("Auto-Box Backend Dashboard", fontsize=15, y=0.98)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _roi_examples(predictions: pd.DataFrame, corrected_dir: Path, out_path: Path, example_count: int) -> None:
    success = predictions[predictions["status"] == "success"].copy()
    if success.empty:
        return
    examples = success.sort_values(["dominant_hue_pct", "runtime_seconds"], ascending=[False, True]).head(example_count)
    cols = 2
    rows = int(np.ceil(len(examples) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13, 5.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(examples):]:
        ax.axis("off")
    for ax, row in zip(axes, examples.itertuples(index=False), strict=False):
        image = _load_corrected(corrected_dir, row.image_id)
        if image is None:
            ax.axis("off")
            continue
        overlay = _draw_boxes(image, pd.Series(row._asdict()))
        ax.imshow(overlay)
        ax.set_title(f"{row.backend} | {row.image_id}\n{row.pred_category} | hue={row.pred_hue} | sev={row.pred_bleaching_severity_continuous:.2f}", fontsize=10)
        ax.axis("off")
    fig.suptitle("Auto-Box ROI Examples", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _robustness_violin(perturbations: pd.DataFrame, out_path: Path) -> None:
    success = perturbations[perturbations["status"] == "success"].copy()
    if success.empty:
        return
    success["severity"] = success["pred_bleaching_severity_continuous"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.0))
    for ax, column, title in zip(axes, ["pred_score_continuous", "severity"], ["Score Distribution Under Perturbations", "Severity Distribution Under Perturbations"], strict=False):
        data = [success[success["backend"] == backend][column].dropna().to_numpy() for backend in ["grounding_dino", "yolo_world"]]
        parts = ax.violinplot(data, showmeans=True, showextrema=False)
        for body, backend in zip(parts["bodies"], ["grounding_dino", "yolo_world"], strict=False):
            body.set_facecolor(BACKEND_COLORS[backend])
            body.set_alpha(0.65)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Grounding DINO", "YOLO-World"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _composition_views(predictions: pd.DataFrame, out_path: Path) -> None:
    success = predictions[predictions["status"] == "success"].copy()
    if success.empty:
        return
    frame = success.sort_values(["backend", "image_id"]).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, max(6.4, len(frame) * 0.35)))
    hue_img = axes[0].imshow(frame[[f"hue_pct_{hue}" for hue in ["b", "c", "d", "e"]]].to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    score_img = axes[1].imshow(frame[[f"score_pct_{score}" for score in range(1, 7)]].to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(["B", "C", "D", "E"])
    axes[1].set_xticks(range(6))
    axes[1].set_xticklabels([str(i) for i in range(1, 7)])
    axes[0].set_yticks(range(len(frame)))
    axes[0].set_yticklabels([f"{row.backend}:{row.image_id}" for row in frame.itertuples(index=False)], fontsize=7)
    axes[1].set_yticks(range(len(frame)))
    axes[1].set_yticklabels([])
    axes[0].set_title("Hue Composition")
    axes[1].set_title("Score Composition")
    fig.colorbar(hue_img, ax=axes[0], fraction=0.046, pad=0.03)
    fig.colorbar(score_img, ax=axes[1], fraction=0.046, pad=0.03)
    fig.suptitle("Box-Based Composition Views", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _chart_detection_breakdown(chart_df: pd.DataFrame) -> list[tuple[str, int]]:
    success = chart_df[chart_df["status"] == "chart_detected"].copy()
    if success.empty or "source" not in success.columns:
        return []
    counts = success["source"].value_counts()
    interesting = counts[counts.index.str.contains("top_half|bottom_half|top_right|detector_", regex=True)]
    return [(str(source), int(count)) for source, count in interesting.items()]


def _write_summary(
    assets_dir: Path,
    chart_df: pd.DataFrame,
    coverage: pd.DataFrame,
    robustness: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    lines = [
        "# Auto-Box Pipeline Summary",
        "",
        "Main thesis claim for this branch of the project:",
        "",
        "`fully automatic chart-referenced coral color-state and bleaching-severity proxy measurement from raw underwater images`",
        "",
        "## Coverage",
        "",
        f"From the full `{int(coverage['total_images'].max())}`-image raw dataset:",
        "",
    ]
    for backend in ["grounding_dino", "yolo_world"]:
        row = coverage[coverage["backend"] == backend].iloc[0]
        label = "Grounding DINO" if backend == "grounding_dino" else "YOLO-World"
        lines.extend(
            [
                f"- `{label}`",
                f"  - chart detected: `{int(row['chart_detected_count'])}/{int(row['total_images'])}`",
                f"  - coral box detected: `{int(row['coral_detected_count'])}/{int(row['total_images'])}`",
                f"  - full pipeline success: `{int(row['full_pipeline_success_count'])}/{int(row['total_images'])}`",
                f"  - mean runtime per image: `{float(row['mean_runtime_seconds']):.2f} s`",
            ]
        )

    contributions = _chart_detection_breakdown(chart_df)
    if contributions:
        lines.extend(["", "Chart detection sources that contributed beyond full-chart matching:", ""])
        for source, count in contributions:
            lines.append(f"- `{source}`: `{count}` images")

    if not robustness.empty:
        lines.extend(["", "## Robustness", ""])
        for backend in ["grounding_dino", "yolo_world"]:
            subset = robustness[robustness["backend"] == backend]
            if subset.empty:
                continue
            row = subset.iloc[0]
            label = "Grounding DINO" if backend == "grounding_dino" else "YOLO-World"
            lines.extend(
                [
                    f"- `{label}`",
                    f"  - perturbation success rate: `{float(row['mean_perturbation_success_rate']):.3f}`",
                    f"  - mean score std: `{float(row['mean_score_std']):.3f}`",
                    f"  - mean hue agreement rate: `{float(row['mean_hue_agreement_rate']):.3f}`",
                    f"  - monotonicity violation rate: `{float(row['monotonicity_violation_rate']):.3f}`",
                ]
            )

    if not comparison.empty:
        row = comparison.iloc[0]
        lines.extend(
            [
                "",
                "## Backend Comparison",
                "",
                f"On the `{int(row['shared_success_count'])}` images where both backends succeeded:",
                "",
                f"- mean box IoU: `{float(row['box_iou_mean']):.3f}`",
                f"- mean score absolute difference: `{float(row['score_abs_diff_mean']):.3f}`",
                f"- hue agreement rate: `{float(row['hue_agreement_rate']):.3f}`",
                f"- category agreement rate: `{float(row['category_agreement_rate']):.3f}`",
                f"- runtime ratio `grounding / yolo`: `{float(row['runtime_ratio_grounding_over_yolo']):.3f}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Generated Assets",
            "",
            "- `coverage_waterfall.png`",
            "- `backend_dashboard.png`",
            "- `roi_box_examples.png`",
            "- `robustness_violins.png`",
            "- `box_composition_views.png`",
            "",
            "The detailed CSV outputs for this run are written locally to `reports/` and are intentionally kept out of Git.",
            "",
        ]
    )
    (assets_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    assets_dir = resolve_path(config, config["paths"]["auto_box_assets_dir"])
    assets_dir.mkdir(parents=True, exist_ok=True)
    corrected_dir = resolve_path(config, config["paths"]["auto_box_corrected_dir"])
    coverage = pd.read_csv(resolve_path(config, config["files"]["auto_box_coverage_summary"]))
    robustness = pd.read_csv(resolve_path(config, config["files"]["auto_box_robustness_summary"]))
    comparison = pd.read_csv(resolve_path(config, config["files"]["auto_box_backend_comparison"]))
    perturbations = pd.read_csv(resolve_path(config, config["files"]["auto_box_perturbations"]))
    chart_df = pd.read_csv(resolve_path(config, config["files"]["auto_chart_detections"]))
    predictions = pd.concat(
        [
            pd.read_csv(resolve_path(config, config["files"]["auto_box_predictions_grounding_dino"])),
            pd.read_csv(resolve_path(config, config["files"]["auto_box_predictions_yolo_world"])),
        ],
        ignore_index=True,
    )
    example_count = 6
    _coverage_waterfall(coverage, assets_dir / "coverage_waterfall.png")
    _backend_dashboard(coverage, robustness, comparison, assets_dir / "backend_dashboard.png")
    _roi_examples(predictions, corrected_dir, assets_dir / "roi_box_examples.png", example_count)
    _robustness_violin(perturbations, assets_dir / "robustness_violins.png")
    _composition_views(predictions, assets_dir / "box_composition_views.png")
    _write_summary(assets_dir, chart_df, coverage, robustness, comparison)
    print(f"Saved auto-box thesis assets to {assets_dir}.")


if __name__ == "__main__":
    main()
