from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_chart_reference_has_expected_shape() -> None:
    chart_reference = pd.read_csv(ROOT / "annotations" / "chart_reference.csv")
    required_columns = {"swatch_id", "hue", "score", "r", "g", "b", "lab_l", "lab_a", "lab_b"}
    assert required_columns.issubset(chart_reference.columns)
    assert len(chart_reference) == 24


def test_health_labels_contains_20_labelled_rows() -> None:
    health_labels = pd.read_csv(ROOT / "annotations" / "health_labels.csv")
    labelled = health_labels[health_labels["hue_gt"].fillna("").astype(str).str.strip() != ""].copy()
    assert len(labelled) == 20
    assert (labelled["category_gt"] == labelled["hue_gt"] + labelled["score_gt"].astype(int).astype(str)).all()


def test_image_index_has_unique_ids() -> None:
    image_index = pd.read_csv(ROOT / "annotations" / "image_index.csv")
    assert len(image_index) == 100
    assert image_index["image_id"].is_unique
