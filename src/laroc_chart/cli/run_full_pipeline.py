"""Run the standard full pipeline and archive per-run artifacts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from laroc_chart.project import load_project_config, resolve_path, root_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--auto-box-config", default="configs/auto_box.yaml")
    parser.add_argument("--eval-config", default="configs/no_gt_evaluation.yaml")
    parser.add_argument("--chart-detector-config", default="configs/chart_box_detector.yaml")
    parser.add_argument("--chart-box-detector-config", default="configs/chart_box_detector.yaml")
    parser.add_argument("--coral-detector-config", default="configs/coral_box_detector.yaml")
    parser.add_argument("--backends", nargs="+", default=["grounding_dino", "yolo_world"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--include-training", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--skip-assets", action="store_true")
    parser.add_argument("--archive-prefix", default="run")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _backend_config_path(backend: str) -> str:
    return f"configs/{backend}.yaml"


def _timestamped_run_dir(config: dict[str, Any], prefix: str) -> Path:
    reports_dir = resolve_path(config, config["files"]["auto_chart_detections"]).parent
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    candidate = reports_dir / f"{prefix}_{stamp}"
    suffix = 1
    while candidate.exists():
        candidate = reports_dir / f"{prefix}_{stamp}_{suffix:02d}"
        suffix += 1
    return candidate


def _git_head(project_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _project_relative(project_root: Path, path: Path) -> Path:
    try:
        return path.resolve().relative_to(project_root.resolve())
    except ValueError:
        return Path(path.name)


def _copy_artifact(project_root: Path, source: Path, artifact_root: Path) -> Path:
    relative = _project_relative(project_root, source)
    destination = artifact_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


def _config_artifacts(config: dict[str, Any], backends: list[str], include_training: bool, include_evaluation: bool, include_assets: bool) -> list[Path]:
    outputs = [
        resolve_path(config, config["files"]["chart_reference"]),
        resolve_path(config, config["files"]["chart_reference_preview"]),
        resolve_path(config, config["files"]["auto_chart_detections"]),
    ]
    for backend in backends:
        key = f"auto_box_predictions_{backend}"
        if key in config["files"]:
            outputs.append(resolve_path(config, config["files"][key]))
    if include_training:
        for key in ["chart_box_detector_predictions", "coral_box_detector_predictions"]:
            if key in config["files"]:
                outputs.append(resolve_path(config, config["files"][key]))
    if include_evaluation:
        for key in [
            "auto_box_coverage_summary",
            "auto_box_perturbations",
            "auto_box_monotonicity",
            "auto_box_robustness_summary",
            "auto_box_backend_comparison",
        ]:
            if key in config["files"]:
                outputs.append(resolve_path(config, config["files"][key]))
    if include_assets:
        assets_dir = resolve_path(config, config["paths"]["auto_box_assets_dir"])
        outputs.extend(
            [
                assets_dir / "coverage_waterfall.png",
                assets_dir / "backend_dashboard.png",
                assets_dir / "roi_box_examples.png",
                assets_dir / "robustness_violins.png",
                assets_dir / "box_composition_views.png",
                assets_dir / "summary.md",
            ]
        )
    return outputs


def _snapshot_outputs(project_root: Path, run_dir: Path, outputs: list[Path]) -> list[str]:
    copied: list[str] = []
    artifact_root = run_dir / "artifacts"
    for path in outputs:
        if not path.exists() or path.is_dir():
            continue
        destination = _copy_artifact(project_root, path, artifact_root)
        copied.append(str(_project_relative(project_root, destination)))
    return copied


def _write_run_summary(run_dir: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# Full Pipeline Run",
        "",
        f"- status: `{manifest['status']}`",
        f"- started_at: `{manifest['started_at']}`",
        f"- finished_at: `{manifest.get('finished_at', '')}`",
        f"- duration_seconds: `{manifest.get('duration_seconds', 0.0):.2f}`",
        f"- git_head: `{manifest.get('git_head') or 'unknown'}`",
        "",
        "## Steps",
        "",
    ]
    for step in manifest["steps"]:
        lines.extend(
            [
                f"- `{step['name']}`",
                f"  - status: `{step['status']}`",
                f"  - duration_seconds: `{step.get('duration_seconds', 0.0):.2f}`",
                f"  - log: `{step['log']}`",
            ]
        )
    if manifest.get("artifacts"):
        lines.extend(["", "## Archived Artifacts", ""])
        for artifact in manifest["artifacts"]:
            lines.append(f"- `{artifact}`")
    (run_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def _stream_step(command: list[str], cwd: Path, log_path: Path, env: dict[str, str], dry_run: bool) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        log_path.write_text("DRY RUN\n" + " ".join(command) + "\n", encoding="utf-8")
        print(f"[dry-run] {' '.join(command)}")
        return 0.0
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(command)}\n\n")
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            handle.write(line)
        return_code = process.wait()
    duration = time.perf_counter() - started
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    return duration


def _step_commands(args: argparse.Namespace) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = [
        {
            "name": "build_chart_reference",
            "cmd": ["-m", "laroc_chart.cli.build_chart_reference", "--config", args.config],
        },
        {
            "name": "detect_chart_auto_seed",
            "cmd": [
                "-m",
                "laroc_chart.cli.detect_chart_auto",
                "--config",
                args.config,
                "--auto-box-config",
                args.auto_box_config,
                "--chart-detector-config",
                args.chart_detector_config,
            ],
        },
    ]
    if args.limit is not None:
        steps[-1]["cmd"].extend(["--limit", str(args.limit)])

    for backend in args.backends:
        command = [
            "-m",
            "laroc_chart.cli.run_auto_box_pipeline",
            "--config",
            args.config,
            "--auto-box-config",
            args.auto_box_config,
            "--backend",
            backend,
            "--backend-config",
            _backend_config_path(backend),
            "--coral-detector-config",
            args.coral_detector_config,
        ]
        if args.limit is not None:
            command.extend(["--limit", str(args.limit)])
        steps.append({"name": f"run_auto_box_pipeline_{backend}_seed", "cmd": command})

    if args.include_training:
        steps.extend(
            [
                {
                    "name": "train_chart_box_detector",
                    "cmd": [
                        "-m",
                        "laroc_chart.cli.train_chart_box_detector",
                        "--config",
                        args.config,
                        "--detector-config",
                        args.chart_box_detector_config,
                    ],
                },
                {
                    "name": "train_coral_box_detector",
                    "cmd": [
                        "-m",
                        "laroc_chart.cli.train_coral_box_detector",
                        "--config",
                        args.config,
                        "--detector-config",
                        args.coral_detector_config,
                    ],
                },
                {
                    "name": "detect_chart_auto_refined",
                    "cmd": [
                        "-m",
                        "laroc_chart.cli.detect_chart_auto",
                        "--config",
                        args.config,
                        "--auto-box-config",
                        args.auto_box_config,
                        "--chart-detector-config",
                        args.chart_detector_config,
                    ],
                },
            ]
        )
        if args.limit is not None:
            steps[-1]["cmd"].extend(["--limit", str(args.limit)])
        for backend in args.backends:
            command = [
                "-m",
                "laroc_chart.cli.run_auto_box_pipeline",
                "--config",
                args.config,
                "--auto-box-config",
                args.auto_box_config,
                "--backend",
                backend,
                "--backend-config",
                _backend_config_path(backend),
                "--coral-detector-config",
                args.coral_detector_config,
            ]
            if args.limit is not None:
                command.extend(["--limit", str(args.limit)])
            steps.append({"name": f"run_auto_box_pipeline_{backend}_refined", "cmd": command})

    if not args.skip_evaluation:
        steps.append(
            {
                "name": "evaluate_auto_box_pipeline",
                "cmd": [
                    "-m",
                    "laroc_chart.cli.evaluate_auto_box_pipeline",
                    "--config",
                    args.config,
                    "--auto-box-config",
                    args.auto_box_config,
                    "--eval-config",
                    args.eval_config,
                ],
            }
        )
    if not args.skip_assets:
        steps.append(
            {
                "name": "generate_auto_box_assets",
                "cmd": [
                    "-m",
                    "laroc_chart.cli.generate_auto_box_assets",
                    "--config",
                    args.config,
                    "--eval-config",
                    args.eval_config,
                ],
            }
        )
    return steps


def main() -> None:
    args = parse_args()
    required_eval_backends = {"grounding_dino", "yolo_world"}
    selected_backends = set(args.backends)
    if args.skip_evaluation and not args.skip_assets:
        raise ValueError("--skip-evaluation requires --skip-assets because asset generation depends on evaluation outputs.")
    if (not args.skip_evaluation or not args.skip_assets) and not required_eval_backends.issubset(selected_backends):
        raise ValueError("Evaluation and asset generation require both 'grounding_dino' and 'yolo_world' backends.")

    config = load_project_config(args.config)
    project_root = root_path(config)
    run_dir = _timestamped_run_dir(config, args.archive_prefix)
    run_dir.mkdir(parents=True, exist_ok=False)

    config_dir = run_dir / "configs"
    for config_path in {
        args.config,
        args.auto_box_config,
        args.eval_config,
        args.chart_detector_config,
        args.chart_box_detector_config,
        args.coral_detector_config,
        *[_backend_config_path(backend) for backend in args.backends],
    }:
        source = (project_root / config_path).resolve()
        if source.exists():
            relative = _project_relative(project_root, source)
            if relative.parts and relative.parts[0] == "configs":
                relative = Path(*relative.parts[1:])
            destination = config_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    manifest: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "cwd": str(project_root),
        "git_head": _git_head(project_root),
        "run_dir": str(run_dir),
        "args": vars(args),
        "steps": [],
        "artifacts": [],
    }
    _write_json(run_dir / "manifest.json", manifest)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    src_path = str(project_root / "src")
    env["PYTHONPATH"] = src_path if not env.get("PYTHONPATH") else f"{src_path}{os.pathsep}{env['PYTHONPATH']}"

    started = time.perf_counter()
    steps = _step_commands(args)
    try:
        for index, step in enumerate(steps, start=1):
            log_path = run_dir / "logs" / f"{index:02d}_{step['name']}.log"
            print(f"\n=== [{index}/{len(steps)}] {step['name']} ===")
            duration = _stream_step([sys.executable, *step["cmd"]], project_root, log_path, env, args.dry_run)
            manifest["steps"].append(
                {
                    "name": step["name"],
                    "status": "success",
                    "duration_seconds": duration,
                    "log": str(_project_relative(project_root, log_path)),
                    "command": [sys.executable, *step["cmd"]],
                }
            )
            _write_json(run_dir / "manifest.json", manifest)

        outputs = _config_artifacts(
            config,
            backends=args.backends,
            include_training=args.include_training,
            include_evaluation=not args.skip_evaluation,
            include_assets=not args.skip_assets,
        )
        manifest["artifacts"] = _snapshot_outputs(project_root, run_dir, outputs)
        manifest["status"] = "success"
    except subprocess.CalledProcessError as exc:
        manifest["status"] = "failed"
        manifest["failed_command"] = exc.cmd
        if len(manifest["steps"]) < len(steps):
            failed_step = steps[len(manifest["steps"])]
            manifest["steps"].append(
                {
                    "name": failed_step["name"],
                    "status": "failed",
                    "duration_seconds": 0.0,
                    "log": str(_project_relative(project_root, run_dir / "logs" / f"{len(manifest['steps']) + 1:02d}_{failed_step['name']}.log")),
                    "command": [sys.executable, *failed_step["cmd"]],
                }
            )
        raise
    finally:
        manifest["finished_at"] = datetime.now().astimezone().isoformat()
        manifest["duration_seconds"] = time.perf_counter() - started
        _write_json(run_dir / "manifest.json", manifest)
        _write_run_summary(run_dir, manifest)
        print(f"\nRun archive: {run_dir}")


if __name__ == "__main__":
    main()
