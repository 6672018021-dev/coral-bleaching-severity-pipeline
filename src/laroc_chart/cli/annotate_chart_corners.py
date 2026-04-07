"""Interactive helper to manually annotate chart corners."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import cv2
import pandas as pd

from laroc_chart.io_utils import read_csv, write_csv
from laroc_chart.project import load_project_config, resolve_path


WINDOW_NAME = "laroc_chart_chart_corners"


@dataclass
class ClickState:
    points: list[tuple[float, float]] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument(
        "--images",
        help="Comma-separated image_ids to annotate, e.g. P8250006,P8250008",
    )
    parser.add_argument(
        "--labeled-missing-only",
        action="store_true",
        help="Only annotate images that already have health labels but still miss chart corners.",
    )
    parser.add_argument(
        "--max-display",
        type=int,
        default=1600,
        help="Maximum display size for the longest image edge.",
    )
    return parser.parse_args()


def _normalize_string(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip()


def _target_image_ids(config: dict, args: argparse.Namespace) -> list[str]:
    if args.images:
        return [item.strip() for item in args.images.split(",") if item.strip()]

    corners = read_csv(resolve_path(config, config["files"]["chart_corners"]))
    missing = corners[
        corners[["x_tl", "y_tl", "x_tr", "y_tr", "x_br", "y_br", "x_bl", "y_bl"]].isna().any(axis=1)
        | corners["verified"].fillna(0).astype(int).eq(0)
    ]["image_id"].tolist()

    if args.labeled_missing_only:
        labels = read_csv(resolve_path(config, config["files"]["health_labels"]))
        labeled = labels[
            _normalize_string(labels["hue_gt"]).ne("")
            & _normalize_string(labels["score_gt"]).ne("")
            & _normalize_string(labels["category_gt"]).ne("")
            & _normalize_string(labels["hue_gt"]).ne("nan")
            & _normalize_string(labels["score_gt"]).ne("nan")
            & _normalize_string(labels["category_gt"]).ne("nan")
        ]["image_id"].tolist()
        labeled_missing = [image_id for image_id in missing if image_id in set(labeled)]
        return labeled_missing

    return missing


def _draw_overlay(image, points: list[tuple[float, float]], scale: float):
    canvas = image.copy()
    help_lines = [
        "Click corners in order: TL -> TR -> BR -> BL",
        "Keys: s=save, r=reset, u=undo, p=skip, q=quit",
    ]
    for idx, (x, y) in enumerate(points, start=1):
        px, py = int(round(x * scale)), int(round(y * scale))
        cv2.circle(canvas, (px, py), 10, (0, 0, 255), -1)
        cv2.putText(canvas, str(idx), (px + 12, py - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
    if len(points) >= 2:
        scaled = [(int(round(x * scale)), int(round(y * scale))) for x, y in points]
        for i in range(len(scaled) - 1):
            cv2.line(canvas, scaled[i], scaled[i + 1], (0, 255, 255), 3)
        if len(scaled) == 4:
            cv2.line(canvas, scaled[-1], scaled[0], (0, 255, 255), 3)
    for idx, line in enumerate(help_lines):
        cv2.putText(canvas, line, (30, 40 + idx * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 3)
        cv2.putText(canvas, line, (30, 40 + idx * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)
    return canvas


def _annotate_single_image(image_path, max_display: int) -> list[tuple[float, float]] | None:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image {image_path}.")
    height, width = image.shape[:2]
    scale = min(1.0, max_display / max(height, width))
    display = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else image
    state = ClickState()

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(state.points) < 4:
            state.points.append((x / scale, y / scale))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    while True:
        canvas = _draw_overlay(display, state.points, scale)
        cv2.imshow(WINDOW_NAME, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            state.points.clear()
        elif key == ord("u") and state.points:
            state.points.pop()
        elif key == ord("p"):
            return None
        elif key == ord("q"):
            raise KeyboardInterrupt
        elif key == ord("s"):
            if len(state.points) != 4:
                print("Need exactly 4 points before saving.")
                continue
            return state.points


def main() -> None:
    args = parse_args()
    config = load_project_config(args.config)
    chart_corners_path = resolve_path(config, config["files"]["chart_corners"])
    image_index = read_csv(resolve_path(config, config["files"]["image_index"]))
    chart_corners = read_csv(chart_corners_path)
    if "source" in chart_corners.columns:
        chart_corners["source"] = chart_corners["source"].astype("object")

    targets = _target_image_ids(config, args)
    if not targets:
        print("No target images found for manual chart-corner annotation.")
        return

    indexed = image_index.set_index("image_id")
    print(f"Annotating {len(targets)} images.")
    try:
        for image_id in targets:
            if image_id not in indexed.index:
                print(f"Skipping unknown image_id {image_id}.")
                continue
            image_path = indexed.loc[image_id, "file_path"]
            print(f"\nAnnotating {image_id}")
            points = _annotate_single_image(image_path, args.max_display)
            if points is None:
                print(f"Skipped {image_id}")
                continue
            row_mask = chart_corners["image_id"] == image_id
            chart_corners.loc[row_mask, [
                "x_tl", "y_tl",
                "x_tr", "y_tr",
                "x_br", "y_br",
                "x_bl", "y_bl",
            ]] = [
                points[0][0], points[0][1],
                points[1][0], points[1][1],
                points[2][0], points[2][1],
                points[3][0], points[3][1],
            ]
            chart_corners.loc[row_mask, "source"] = "manual"
            chart_corners.loc[row_mask, "verified"] = 1
            write_csv(chart_corners, chart_corners_path)
            print(f"Saved corners for {image_id}")
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
