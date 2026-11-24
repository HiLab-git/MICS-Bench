from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"


@dataclass(frozen=True)
class MICSConfig:
    repo_root: Path
    data_root: Path
    config_root: Path
    raw_schema_dir: Path
    schemas_dir: Path
    protocols_dir: Path
    splits_dir: Path
    raw_dir: Path
    canonical_dir: Path
    episodes_dir: Path
    predictions_dir: Path
    reports_dir: Path
    checkpoint_base: Path | None = None
    lmdb_path: Path | None = None
    json_info: Path | None = None
    conda_python: Path | None = None
    model_registry: Path | None = None
    runtime_cache_root: Path | None = None
    allow_local_tmp_lmdb: bool = False
    local_lmdb_path: Path | None = None

    @property
    def experiments_dir(self) -> Path:
        return self.protocols_dir / "experiments"

    @property
    def dataset_protocols_dir(self) -> Path:
        return self.protocols_dir / "datasets"

    @property
    def runtime_transforms_dir(self) -> Path:
        return self.protocols_dir / "runtime_transforms"

    @property
    def registry_path(self) -> Path:
        return self.data_root / "registries" / "mics_registry.json"

    @property
    def canonical_manifests_dir(self) -> Path:
        return self.canonical_dir / "manifests"


def _resolve(value: str | Path | None, base: Path | None = None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    root = base or Path.cwd()
    return (root / path).resolve()


def load_mics_config(config_path: str | Path | None = None) -> MICSConfig:
    path = Path(config_path or DEFAULT_CONFIG_PATH).expanduser().resolve()
    if config_path in (None, DEFAULT_CONFIG_PATH, str(DEFAULT_CONFIG_PATH)) and not path.exists():
        path = path.with_name("paths.example.yaml")
    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    repo_root = _resolve(raw.get("repo_root"), path.parent)
    data_root = _resolve(os.environ.get("MICS_DATA_ROOT") or raw.get("data_root"), path.parent)
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]
    if data_root is None:
        raise ValueError(f"data_root missing in {path}")

    config_section = raw.get("config", {}) or {}
    data_section = raw.get("data", {}) or {}
    runtime = raw.get("runtime", {}) or {}
    models = raw.get("models", {}) or {}
    envs = raw.get("envs", {}) or {}

    unsupported_sections = sorted(set(raw).intersection({"leg" + "acy", "external"}))
    if unsupported_sections:
        sections = ", ".join(unsupported_sections)
        raise ValueError(f"Unsupported standalone MICS config section(s): {sections}")

    config_root = repo_root / "configs"
    checkpoint_base_value = models.get("checkpoint_base")
    lmdb_value = runtime.get("local_lmdb_path") if runtime.get("allow_local_tmp_lmdb") and runtime.get("local_lmdb_path") else runtime.get("lmdb_path")
    json_info_value = runtime.get("json_info")

    return MICSConfig(
        repo_root=repo_root,
        data_root=data_root,
        config_root=config_root,
        raw_schema_dir=config_root / config_section.get("raw_schema_dir", "00_raw_schema"),
        schemas_dir=config_root / config_section.get("schemas_dir", "01schemas"),
        protocols_dir=config_root / config_section.get("protocols_dir", "02protocols"),
        splits_dir=config_root / config_section.get("splits_dir", "03splits"),
        raw_dir=data_root / data_section.get("raw_dir", "00raw"),
        canonical_dir=data_root / data_section.get("canonical_dir", "canonical"),
        episodes_dir=data_root / data_section.get("episodes_dir", "01episodes"),
        predictions_dir=data_root / data_section.get("predictions_dir", "02predictions"),
        reports_dir=data_root / data_section.get("reports_dir", "03reports"),
        checkpoint_base=_resolve(checkpoint_base_value, data_root),
        lmdb_path=_resolve(lmdb_value, data_root),
        json_info=_resolve(json_info_value, data_root),
        conda_python=_resolve(envs.get("men_python") or envs.get("python"), repo_root),
        model_registry=_resolve(models.get("registry"), data_root),
        runtime_cache_root=_resolve(runtime.get("cache_root"), data_root),
        allow_local_tmp_lmdb=bool(runtime.get("allow_local_tmp_lmdb", False)),
        local_lmdb_path=_resolve(runtime.get("local_lmdb_path"), data_root),
    )
