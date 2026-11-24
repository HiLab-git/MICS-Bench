from __future__ import annotations

import argparse
from pathlib import Path

from mics.core.config import DEFAULT_CONFIG_PATH, load_mics_config
from mics.core.paths import ProjectPaths
from mics.data.episodes import EpisodeStore, build_auto_episodes
from mics.data.manifest import ManifestStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Build automatic patient-level episodes from a manifest.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path config YAML.")
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--manifest", required=True, help="Manifest JSONL path, relative to data_root allowed.")
    parser.add_argument("--output", required=True, help="Episode JSONL path, relative to data_root allowed.")
    parser.add_argument("--num-shots", type=int, default=1)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--support-pool-size", type=int, default=None)
    parser.add_argument("--query-num", type=int, default=None)
    parser.add_argument("--query-sort-policy", default="pid_lex")
    args = parser.parse_args()

    cfg = load_mics_config(args.config)
    paths = ProjectPaths(Path(args.base_dir).resolve() if args.base_dir else cfg.data_root, repo_root=cfg.repo_root, config_root=cfg.config_root)
    manifest_path = paths.resolve(args.manifest)
    output_path = paths.resolve(args.output)
    records = ManifestStore(manifest_path).read()
    episodes = build_auto_episodes(
        records,
        num_shots=args.num_shots,
        max_folds=args.max_folds,
        support_pool_size=args.support_pool_size,
        query_num=args.query_num,
        query_sort_policy=args.query_sort_policy,
    )
    count = EpisodeStore(output_path).write(episodes)
    print(f"Wrote episodes: {output_path} ({count})")


if __name__ == "__main__":
    main()
