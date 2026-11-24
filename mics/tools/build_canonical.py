from __future__ import annotations

import argparse
from pathlib import Path

from mics.core.config import DEFAULT_CONFIG_PATH, load_mics_config
from mics.core.paths import ensure_layout_from_config
from mics.data.canonical import convert_dataset
from mics.data.schema import load_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical data and manifest from a dataset schema.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path config YAML.")
    parser.add_argument("--base-dir", default=None, help="Benchmark data root. Defaults to data_root from config.")
    parser.add_argument("--schema", required=True, help="Schema YAML path under configs/01schemas or absolute path.")
    parser.add_argument("--manifest-name", default=None, help="Output manifest filename under canonical/manifests/.")
    parser.add_argument("--max-cases", type=int, default=None, help="Maximum number of cases to convert.")
    parser.add_argument(
        "--include-empty-labels",
        action="store_true",
        help="When max-cases is set, allow selecting cases without target foreground.",
    )
    args = parser.parse_args()

    cfg = load_mics_config(args.config)
    base_dir = Path(args.base_dir) if args.base_dir else cfg.data_root
    ensure_layout_from_config(args.config)
    schema_path = Path(args.schema)
    if not schema_path.is_absolute():
        schema_path = cfg.schemas_dir / schema_path.name if (cfg.schemas_dir / schema_path.name).exists() else cfg.repo_root / args.schema
    schema = load_schema(schema_path, base_dir=base_dir, repo_root=cfg.repo_root, mics_cfg=cfg)
    manifest_path = convert_dataset(
        schema,
        base_dir,
        manifest_name=args.manifest_name,
        repo_root=cfg.repo_root,
        max_cases=args.max_cases,
        require_foreground=not args.include_empty_labels,
    )
    print(f"Wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
