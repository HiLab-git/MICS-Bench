from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from mics.core.config import MICSConfig, load_mics_config
from mics.core.paths import ProjectPaths, load_yaml, resolve_config_path, resolve_path


@dataclass
class RawDatasetSchema:
    dataset_name: str
    raw_dataset_root: str | None = None
    raw_image_dir: str | None = None
    raw_label_dir: str | None = None
    raw_metadata_file: str | None = None
    raw_image_format: str | None = None
    raw_label_format: str | None = None
    raw_file_naming_pattern: str | None = None
    raw_patient_id_rule: str | None = None
    raw_case_id_rule: str | None = None
    raw_image_id_rule: str | None = None
    raw_label_values: dict[str, Any] = field(default_factory=dict)
    raw_rgb_mask_colors: dict[str, Any] = field(default_factory=dict)
    raw_dimension_convention: str | None = None
    raw_modality_or_channel_info: dict[str, Any] = field(default_factory=dict)
    raw_metadata_columns: list[str] = field(default_factory=list)
    known_raw_data_issues: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RawDatasetSchema":
        raw = dict(data.get("raw", {}))
        if not raw:
            raw = {
                k: v
                for k, v in data.items()
                if k
                in {
                    "img_root",
                    "lab_root",
                    "image_root",
                    "label_root",
                    "root",
                    "layout",
                    "file_demo",
                    "image_glob",
                    "label_glob",
                    "mat_image_key",
                    "mat_label_key",
                    "mat_label_keys",
                    "pet_modality",
                    "source_kind",
                    "channel_axis",
                    "channels",
                }
            }
        return cls(
            dataset_name=data["dataset_name"],
            raw_dataset_root=data.get("raw_dataset_root") or raw.get("root"),
            raw_image_dir=data.get("raw_image_dir") or raw.get("img_root") or raw.get("image_root"),
            raw_label_dir=data.get("raw_label_dir") or raw.get("lab_root") or raw.get("label_root"),
            raw_metadata_file=data.get("raw_metadata_file"),
            raw_image_format=data.get("raw_image_format"),
            raw_label_format=data.get("raw_label_format"),
            raw_file_naming_pattern=data.get("raw_file_naming_pattern") or raw.get("image_glob"),
            raw_patient_id_rule=data.get("raw_patient_id_rule", "case_id"),
            raw_case_id_rule=data.get("raw_case_id_rule", "filename_stem"),
            raw_image_id_rule=data.get("raw_image_id_rule", "filename_stem"),
            raw_label_values=data.get("raw_label_values", {}),
            raw_rgb_mask_colors=data.get("raw_rgb_mask_colors", {}),
            raw_dimension_convention=data.get("raw_dimension_convention") or raw.get("channel_axis"),
            raw_modality_or_channel_info=data.get("raw_modality_or_channel_info") or raw.get("channels", {}),
            raw_metadata_columns=list(data.get("raw_metadata_columns", [])),
            known_raw_data_issues=list(data.get("known_raw_data_issues", [])),
            raw=raw,
        )

    def to_raw_dict(self) -> dict[str, Any]:
        return dict(self.raw)


@dataclass
class DatasetSchema:
    dataset_name: str
    modality: str
    dimension: str
    raw: dict[str, Any] = field(default_factory=dict)
    canonical: dict[str, Any] = field(default_factory=dict)
    label_mapping: dict[Any, int] = field(default_factory=dict)
    rgb_label_mapping: dict[str, int] = field(default_factory=dict)
    canonical_labels: dict[Any, str] = field(default_factory=dict)
    derived_labels: dict[str, dict[str, Any]] = field(default_factory=dict)
    valid_region: dict[str, Any] = field(default_factory=dict)
    valid_slice: dict[str, Any] = field(default_factory=dict)
    support_selection: dict[str, Any] = field(default_factory=dict)
    quality_control: dict[str, Any] = field(default_factory=dict)
    runtime_transform: dict[str, Any] = field(default_factory=dict)
    image_channels: dict[str, Any] = field(default_factory=dict)
    raw_schema_path: str | None = None
    schema_level: str | None = None
    deprecated: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetSchema":
        cls_map = data.get("cls_map") or {}
        derived = data.get("derived_labels") or {}
        if not derived and cls_map:
            for label_id, name in cls_map.items():
                derived[str(name)] = {"rule": f"label == {int(label_id)}"}
        canonical_labels = data.get("canonical_labels") or {0: "background", **{int(k): v for k, v in cls_map.items()}}
        return cls(
            dataset_name=data["dataset_name"],
            modality=data.get("modality", "unknown"),
            dimension=str(data.get("dimension", "2D")).upper(),
            raw=data.get("raw", {}),
            canonical=data.get("canonical", {}),
            label_mapping=data.get("label_mapping", {}),
            rgb_label_mapping=data.get("rgb_label_mapping", {}),
            canonical_labels=canonical_labels,
            derived_labels=derived,
            valid_region=data.get("valid_region", {}),
            valid_slice=data.get("valid_slice", {}),
            support_selection=data.get("support_selection", {}),
            quality_control=data.get("quality_control", {}),
            runtime_transform=data.get("runtime_transform", {}),
            image_channels=dict(data.get("image_channels") or {}),
            raw_schema_path=data.get("raw_schema"),
            schema_level=data.get("schema_level"),
            deprecated=bool(data.get("deprecated")),
        )

    def raw_path(self, key: str, paths: ProjectPaths) -> Path | None:
        value = self.raw.get(key)
        return resolve_path(value, paths.base_dir)


def load_raw_schema(path: str | Path, base_dir: str | Path | None = None) -> RawDatasetSchema:
    cfg = load_yaml(path, base_dir=base_dir)
    return RawDatasetSchema.from_dict(cfg)


def merge_raw_and_canonical(raw_schema: RawDatasetSchema, canonical_data: dict[str, Any]) -> DatasetSchema:
    merged = dict(canonical_data)
    merged["raw"] = raw_schema.to_raw_dict()
    merged.setdefault("dataset_name", raw_schema.dataset_name)
    return DatasetSchema.from_dict(merged)


def load_schema(
    path: str | Path,
    base_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    mics_cfg: MICSConfig | None = None,
) -> DatasetSchema:
    cfg = load_yaml(path, base_dir=base_dir)
    raw_schema_ref = cfg.get("raw_schema")
    if raw_schema_ref:
        repo = repo_root or (mics_cfg.repo_root if mics_cfg else None)
        if repo is None:
            raise ValueError("raw_schema reference requires repo_root or mics_cfg")
        raw_path = resolve_config_path(raw_schema_ref, repo)
        if raw_path is None or not raw_path.exists():
            raise FileNotFoundError(f"raw schema not found: {raw_schema_ref}")
        raw_schema = load_raw_schema(raw_path)
        return merge_raw_and_canonical(raw_schema, cfg)
    return DatasetSchema.from_dict(cfg)


def discover_schema_paths(schemas_dir: Path) -> list[Path]:
    if not schemas_dir.exists():
        return []
    return sorted(p for p in schemas_dir.glob("*.yaml") if p.is_file())


def load_schema_by_dataset(
    dataset_name: str,
    *,
    mics_cfg: MICSConfig | None = None,
    repo_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> DatasetSchema:
    cfg = mics_cfg or load_mics_config()
    repo = Path(repo_root or cfg.repo_root)
    schema_path = cfg.schemas_dir / f"{dataset_name}.yaml"
    if not schema_path.exists():
        for candidate in discover_schema_paths(cfg.schemas_dir):
            data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
            if data.get("dataset_name") == dataset_name and not data.get("deprecated"):
                schema_path = candidate
                break
    return load_schema(schema_path, base_dir=data_root or cfg.data_root, repo_root=repo, mics_cfg=cfg)
