from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mics.core.config import DEFAULT_CONFIG_PATH


def _parse_multi_str(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    items: list[str] = []
    for value in values:
        items.extend(part.strip() for part in str(value).split(","))
    out = [item for item in items if item]
    return out or None


def _parse_multi_int(values: list[str] | None) -> list[int] | None:
    items = _parse_multi_str(values)
    if items is None:
        return None
    return [int(item) for item in items]


def _build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.models:
        overrides["models"] = args.models
    if args.tasks:
        overrides["tasks"] = args.tasks
    if args.shots:
        overrides["shots"] = args.shots
    if args.seeds:
        overrides["seeds"] = args.seeds
    if args.support_pool_size is not None:
        overrides["support_pool_size"] = int(args.support_pool_size)
    if args.query_num is not None:
        overrides["query_num"] = int(args.query_num)
    if args.folds is not None:
        overrides["folds"] = int(args.folds)
    if args.parallel is not None:
        overrides["parallel"] = int(args.parallel)
    return overrides


def _load_runner() -> Callable[..., Path]:
    from mics.inference.benchmark_adapter import run_experiment

    return run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MICS benchmark with lightweight CLI overrides.",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to MICS path config YAML.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="Experiment YAML path (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Optional override for experiment base directory.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model aliases, supports space/comma forms (e.g. medsam vit or medsam,vit).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Task filters, supports space/comma forms.",
    )
    parser.add_argument(
        "--shots",
        nargs="+",
        default=None,
        help="Shot values, supports space/comma forms.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Seed values, supports space/comma forms.",
    )
    parser.add_argument(
        "--support-pool-size",
        type=int,
        default=None,
        help="Override support_pool_size.",
    )
    parser.add_argument(
        "--query-num",
        type=int,
        default=None,
        help="Override query_num. Use small values for smoke inference.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=None,
        help="Override max folds.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Reserved worker count for orchestration (currently informational).",
    )
    parser.add_argument(
        "--cuda-visible-devices",
        default=None,
        help="Set CUDA_VISIBLE_DEVICES before execution.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved overrides only; do not execute inference.",
    )
    args = parser.parse_args()

    args.models = _parse_multi_str(args.models)
    args.tasks = _parse_multi_str(args.tasks)
    args.shots = _parse_multi_int(args.shots)
    args.seeds = _parse_multi_int(args.seeds)
    overrides = _build_overrides(args)

    experiment_path = Path(args.experiment)
    config_path = Path(args.config)
    base_dir = Path(args.base_dir) if args.base_dir else None
    cuda_visible_devices = (
        str(args.cuda_visible_devices).strip() if args.cuda_visible_devices is not None else None
    )
    if cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

    if args.dry_run:
        print(
            json.dumps(
                {
                    "config": str(config_path),
                    "experiment": str(experiment_path),
                    "base_dir": str(base_dir) if base_dir else None,
                    "cuda_visible_devices": cuda_visible_devices,
                    "parallel": int(args.parallel or 1),
                    "overrides": overrides,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    run_experiment = _load_runner()
    start = time.time()
    result = run_experiment(
        experiment_path,
        config_path=config_path,
        override_base_dir=base_dir,
        experiment_overrides=overrides,
    )
    elapsed_s = round(time.time() - start, 3)
    print(
        json.dumps(
            {
                "metrics_csv": str(result),
                "elapsed_seconds": elapsed_s,
                "cuda_visible_devices": cuda_visible_devices,
                "parallel": int(args.parallel or 1),
                "overrides": overrides,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
