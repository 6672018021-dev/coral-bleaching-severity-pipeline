from pathlib import Path

from laroc_chart.io_utils import load_yaml


ROOT = Path(__file__).resolve().parents[1]


def test_project_config_contains_required_keys() -> None:
    config = load_yaml(ROOT / "configs" / "project.yaml")
    assert "paths" in config
    assert "files" in config
    assert "project" in config
    assert "chart" in config
    assert "image_index" in config["files"]
    assert "auto_box_predictions_yolo_world" in config["files"]
