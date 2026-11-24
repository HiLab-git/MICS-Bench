from __future__ import annotations

import argparse
import json
from pathlib import Path

from mics.core.config import DEFAULT_CONFIG_PATH, load_mics_config
from mics.core.paths import ProjectPaths
from mics.data.manifest import ManifestStore
from mics.data.splits import build_fewshot_split, build_train_val_test_split, write_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Build patient-level splits and leakage reports.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path config YAML.")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--manifest", required=True, help="Manifest JSONL path, relative to data_root allowed.")
    parser.add_argument("--output", default=None, help="Split JSON path, relative to configs/03splits allowed.")
    parser.add_argument("--dataset", default=None, help="Dataset name for per-dataset split directory.")
    parser.add_argument("--mode", choices=["train_val_test", "fewshot"], default="fewshot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--support-size", type=int, default=1)
    parser.add_argument("--query-size", type=int, default=None)
    parser.add_argument("--dataset-filter", action="append", default=None, help="Optional dataset filter. Repeatable.")
    args = parser.parse_args()

    cfg = load_mics_config(args.config)
    paths = ProjectPaths.from_mics_config(cfg)
    manifest_path = paths.resolve(args.manifest)
    records = ManifestStore(manifest_path).read()
    dataset_filter = set(args.dataset_filter) if args.dataset_filter else None

    if args.mode == "fewshot":
        split = build_fewshot_split(
            records,
            seed=args.seed,
            support_size=args.support_size,
            query_size=args.query_size,
            dataset_filter=dataset_filter,
        )
        default_name = f"seed_{args.seed}.json"
    else:
        split = build_train_val_test_split(
            records,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            dataset_filter=dataset_filter,
        )
        default_name = f"seed_{args.seed}.json"

    dataset_name = args.dataset or (records[0]["dataset"] if records else "unknown")
    if args.output:
        out_path = paths.resolve_config(args.output) or cfg.splits_dir / dataset_name / Path(args.output).name
    else:
        out_path = cfg.splits_dir / dataset_name / default_name

    patient_split = {
        "dataset": dataset_name,
        "seed": args.seed,
        "split_level": "patient_id",
        "strategy": "patient_level_random",
        "source_manifest": str(manifest_path.relative_to(paths.base_dir)),
        "source_manifest_hash": "",
        "train_patients": split.get("train", []),
        "val_patients": split.get("val", []),
        "test_patients": split.get("test", []),
        "support_pool_patients": split.get("support", []),
        "query_pool_patients": split.get("query", []),
        "excluded_patients": [],
        "patient_id_source": "case_id",
        "leakage_check": split.get("leakage_check", {}),
    }
    write_split(out_path, patient_split)

    report_dir = paths.reports / "split_check"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "leakage_check.json").write_text(
        json.dumps(patient_split["leakage_check"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary = {
        "split_path": str(out_path),
        "dataset": dataset_name,
        "split_level": patient_split["split_level"],
        "seed": args.seed,
        "pool_sizes": patient_split["leakage_check"].get("pool_sizes", {}),
        "leakage_passed": patient_split["leakage_check"].get("passed", False),
    }
    (report_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
