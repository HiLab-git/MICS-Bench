from __future__ import annotations

import argparse
from pathlib import Path

from mics.core.config import DEFAULT_CONFIG_PATH
from mics.inference.benchmark_adapter import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run MICS train-free in-context segmentation."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to the MICS path config YAML.",
    )
    parser.add_argument(
        "--experiment",
        required=True,
        help="Experiment YAML path under the MICS data root, or an absolute path.",
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Optional override for the experiment base directory.",
    )
    args = parser.parse_args()

    result = run_experiment(
        Path(args.experiment),
        config_path=Path(args.config),
        override_base_dir=Path(args.base_dir) if args.base_dir else None,
    )
    print(f"Wrote metrics: {result}")


if __name__ == "__main__":
    main()
