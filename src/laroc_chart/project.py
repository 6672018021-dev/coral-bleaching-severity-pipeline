"""Project-level config and path helpers."""

from __future__ import annotations

from pathlib import Path

from .io_utils import load_yaml


def load_project_config(config_path: str | Path = "configs/project.yaml") -> dict:
    config = load_yaml(config_path)
    config["_root"] = str(Path(config_path).resolve().parent.parent)
    return config


def root_path(config: dict) -> Path:
    return Path(config["_root"])


def resolve_path(config: dict, path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return root_path(config) / path
