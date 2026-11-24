from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from mics.core.config import MICSConfig, load_mics_config


def resolve_path(path: str | Path | None, base_dir: str | Path) -> Path | None:
    """Resolve a configured path against base_dir unless already absolute."""
    if path is None:
        return None
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return Path(base_dir).expanduser().resolve() / p


def resolve_config_path(path: str | Path | None, repo_root: str | Path) -> Path | None:
    if path is None:
        return None
    p = Path(path).expanduser()
    if p.is_absolute():
        return p.resolve()
    repo = Path(repo_root).expanduser().resolve()
    if p.parts and p.parts[0] == "configs":
        return (repo / p).resolve()
    return (repo / "configs" / p).resolve()


def load_yaml(path: str | Path, base_dir: str | Path | None = None) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if base_dir is not None:
        data.setdefault("base_dir", str(Path(base_dir).expanduser().resolve()))
    else:
        parent = path.parent.name
        if parent in {"01schemas", "00_raw_schema", "experiments", "datasets", "runtime_transforms"}:
            data.setdefault("base_dir", str(path.parent.parent.parent if parent in {"experiments", "datasets", "runtime_transforms"} else path.parent.parent))
        elif parent == "schemas":
            data.setdefault("base_dir", str(path.parent.parent))
        else:
            data.setdefault("base_dir", str(path.parent))
    return data


@dataclass(frozen=True)
class ProjectPaths:
    base_dir: Path
    repo_root: Path | None = None
    config_root: Path | None = None

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], default_base: str | Path | None = None, repo_root: str | Path | None = None) -> "ProjectPaths":
        base = cfg.get("base_dir", default_base or ".")
        return cls(
            Path(base).expanduser().resolve(),
            Path(repo_root).expanduser().resolve() if repo_root else None,
            Path(cfg.get("config_root")).expanduser().resolve() if cfg.get("config_root") else None,
        )

    @classmethod
    def from_mics_config(cls, mics_cfg: MICSConfig) -> "ProjectPaths":
        return cls(
            base_dir=mics_cfg.data_root,
            repo_root=mics_cfg.repo_root,
            config_root=mics_cfg.config_root,
        )

    @property
    def raw(self) -> Path:
        return self.base_dir / "00raw"

    @property
    def canonical(self) -> Path:
        return self.base_dir / "canonical"

    @property
    def manifests(self) -> Path:
        return self.canonical / "manifests"

    @property
    def episodes(self) -> Path:
        return self.base_dir / "01episodes"

    @property
    def runtime_cache(self) -> Path:
        return self.base_dir / "runtime_cache"

    @property
    def predictions(self) -> Path:
        return self.base_dir / "02predictions"

    @property
    def reports(self) -> Path:
        return self.base_dir / "03reports"

    @property
    def schemas(self) -> Path:
        if self.config_root is not None:
            return self.config_root / "01schemas"
        return self.base_dir / "schemas"

    @property
    def raw_schema(self) -> Path:
        if self.config_root is not None:
            return self.config_root / "00_raw_schema"
        return self.base_dir / "schemas"

    @property
    def splits(self) -> Path:
        if self.config_root is not None:
            return self.config_root / "03splits"
        return self.base_dir / "splits"

    @property
    def protocols(self) -> Path:
        if self.config_root is not None:
            return self.config_root / "02protocols"
        return self.base_dir / "protocols"

    def resolve(self, path: str | Path | None) -> Path | None:
        return resolve_path(path, self.base_dir)

    def resolve_config(self, path: str | Path | None) -> Path | None:
        if path is None:
            return None
        repo = self.repo_root or self.config_root
        if repo is None:
            return resolve_path(path, self.base_dir)
        return resolve_config_path(path, repo)


def ensure_layout(base_dir: str | Path, repo_root: str | Path | None = None) -> ProjectPaths:
    repo = Path(repo_root).expanduser().resolve() if repo_root else None
    paths = ProjectPaths(Path(base_dir).expanduser().resolve(), repo_root=repo, config_root=(repo / "configs") if repo else None)
    dirs = [
        paths.raw,
        paths.canonical / "images",
        paths.canonical / "labels",
        paths.canonical / "metadata",
        paths.manifests,
        paths.episodes,
        paths.runtime_cache,
        paths.predictions,
        paths.reports / "validation",
        paths.reports / "foreground_stats",
        paths.reports / "split_check",
        paths.reports / "prediction_qc",
        paths.base_dir / "fix_log",
    ]
    if paths.config_root is not None:
        dirs.extend(
            [
                paths.config_root / "00_raw_schema",
                paths.config_root / "01schemas",
                paths.config_root / "02protocols" / "datasets",
                paths.config_root / "02protocols" / "experiments",
                paths.config_root / "02protocols" / "runtime_transforms",
                paths.config_root / "03splits",
            ]
        )
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return paths


def ensure_layout_from_config(config_path: str | Path | None = None) -> ProjectPaths:
    cfg = load_mics_config(config_path)
    paths = ensure_layout(cfg.data_root, cfg.repo_root)
    return paths
