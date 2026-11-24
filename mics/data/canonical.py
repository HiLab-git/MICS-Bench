from __future__ import annotations

import csv
import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from mics.core.paths import ProjectPaths, ensure_layout, resolve_path
from mics.data.io import ImageRecord, is_nifti, read_image, read_nifti_ras_radiology, write_image
from mics.data.manifest import ManifestStore
from mics.data.rules import apply_label_rule, remap_labels, rgb_to_index
from mics.data.schema import DatasetSchema


def extract_key(path: str | Path) -> str:
    base = Path(path).name
    name = base
    for ext in (".nii.gz", ".nii", ".mhd", ".dcm", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    nums = re.findall(r"\d+", name)
    if nums:
        return "_".join(str(int(n)) for n in nums)
    letters = re.findall(r"[A-Za-z]+", name)
    return "_".join(letters) if letters else name


def scan_pairs(schema: DatasetSchema, paths: ProjectPaths) -> list[tuple[Path, Path | None, str]]:
    raw = schema.raw
    if raw.get("layout") == "pet_fdg_psma":
        root = resolve_path(raw.get("root"), paths.base_dir)
        pet_modality = str(raw.get("pet_modality", "")).upper()
        if root is None:
            raise ValueError(f"{schema.dataset_name}: raw.root missing")
        pairs = []
        for case_dir in sorted(root.glob("train_*")):
            mod_dir = case_dir / pet_modality
            img = mod_dir / "PET.nii.gz"
            lab = mod_dir / "TTB.nii.gz"
            if img.exists():
                pairs.append((img, lab if lab.exists() else None, f"{case_dir.name}_{pet_modality.lower()}"))
        return pairs

    img_root = resolve_path(raw.get("img_root") or raw.get("image_root") or raw.get("images"), paths.base_dir)
    lab_root = resolve_path(raw.get("lab_root") or raw.get("label_root") or raw.get("labels"), paths.base_dir)
    if img_root is None:
        raise ValueError(f"{schema.dataset_name}: raw.img_root/image_root missing")
    file_demo = raw.get("file_demo")
    if isinstance(file_demo, set):
        file_demo = list(file_demo)

    if file_demo:
        img_pattern, lab_pattern = list(file_demo)
        img_files = sorted(Path(p) for p in glob.glob(str(img_root / img_pattern)))
        lab_files = sorted(Path(p) for p in glob.glob(str(lab_root / lab_pattern))) if lab_root else []
    else:
        image_glob = raw.get("image_glob", "*")
        label_glob = raw.get("label_glob", "*")
        img_files = sorted(Path(p) for p in glob.glob(str(img_root / image_glob)))
        lab_files = sorted(Path(p) for p in glob.glob(str(lab_root / label_glob))) if lab_root else []

    lab_by_key = {extract_key(p): p for p in lab_files}
    pairs = []
    for img in img_files:
        key = extract_key(img)
        label = lab_by_key.get(key)
        if label is None and key.endswith("_0"):
            label = lab_by_key.get(key[:-2])
        pairs.append((img, label, key[:-2] if key.endswith("_0") and label is not None else key))
    return pairs


def _read_mat_volume(
    schema: DatasetSchema,
    path: Path,
    *,
    key: str | None,
    as_label: bool,
) -> ImageRecord:
    """Read a configured MAT volume into canonical slice-first ZYX order."""
    record = read_image(path, as_label=as_label, key=key)
    source_layout = str(schema.raw.get("mat_dimension_order") or "").upper()
    if not source_layout:
        return record
    if source_layout not in {"HWZ", "ZYX"}:
        raise ValueError(
            f"{schema.dataset_name}: unsupported mat_dimension_order={source_layout!r}; "
            "expected HWZ or ZYX"
        )
    if record.array.ndim != 3:
        raise ValueError(
            f"{schema.dataset_name}: MAT volume {path} key={key!r} must be 3D, "
            f"got shape {record.array.shape}"
        )

    array = np.transpose(record.array, (2, 0, 1)) if source_layout == "HWZ" else record.array
    if as_label:
        array = (np.isfinite(array) & (array > 0)).astype(np.uint8)
    else:
        array = array.astype(np.float32, copy=False)

    metadata = dict(record.metadata or {})
    metadata.update(
        {
            "source_layout": source_layout,
            "array_layout": "ZYX",
            "dimension_order": "ZYX",
        }
    )
    return ImageRecord(
        array=np.ascontiguousarray(array),
        path=record.path,
        affine=record.affine,
        spacing=record.spacing,
        header=record.header,
        metadata=metadata,
    )


def pair_has_target_foreground(label_path: Path | None, schema: DatasetSchema) -> bool:
    if label_path is None:
        return False
    try:
        if schema.raw.get("mat_dimension_order"):
            label_rec = _read_mat_volume(
                schema,
                label_path,
                key=schema.raw.get("mat_label_key"),
                as_label=True,
            )
        else:
            label_rec = read_image(label_path, as_label=True, key=schema.raw.get("mat_label_key"))
        mat_label_keys = schema.raw.get("mat_label_keys") or {}
        if mat_label_keys:
            label_arr = np.zeros_like(label_rec.array, dtype=np.int32)
            for idx, key in enumerate(mat_label_keys.values(), start=1):
                part = read_image(label_path, as_label=True, key=key).array
                label_arr[part > 0] = idx
        else:
            label_arr = rgb_to_index(label_rec.array, schema.rgb_label_mapping)
        label_arr = remap_labels(label_arr, schema.label_mapping)
        for task_cfg in schema.derived_labels.values():
            rule = task_cfg.get("rule", task_cfg) if isinstance(task_cfg, dict) else task_cfg
            if int(apply_label_rule(label_arr, rule).sum()) > 0:
                return True
    except Exception:
        return False
    return False


def select_pairs(
    pairs: Iterable[tuple[Path, Path | None, str]],
    schema: DatasetSchema,
    *,
    max_cases: int | None = None,
    require_foreground: bool = True,
) -> list[tuple[Path, Path | None, str]]:
    pair_list = list(pairs)
    if max_cases is not None and int(max_cases) <= 0:
        raise ValueError("max_cases must be > 0")

    scan_limit = int(schema.raw.get("max_scan_pairs", len(pair_list)))
    if scan_limit < 0:
        scan_limit = 0
    scan_limit = min(scan_limit, len(pair_list))

    selected: list[tuple[Path, Path | None, str]] = []
    for image_path, label_path, case_id in pair_list[:scan_limit]:
        if require_foreground and not pair_has_target_foreground(label_path, schema):
            continue
        selected.append((image_path, label_path, case_id))
        if max_cases is not None and len(selected) >= int(max_cases):
            break
    return selected


def _canonical_ext(schema: DatasetSchema, *, label: bool) -> str:
    cfg = schema.canonical
    fmt = cfg.get("label_format" if label else "image_format")
    if fmt:
        return fmt if str(fmt).startswith(".") else f".{fmt}"
    return ".nii.gz" if schema.dimension in {"3D", "4D"} else ".tif"


def _record_shape(arr: np.ndarray, dimension: str) -> dict[str, Any]:
    if dimension == "4D" and arr.ndim >= 4:
        return {"shape_zyx": list(arr.shape[1:4])}
    if dimension == "3D" and arr.ndim >= 3:
        return {"shape_zyx": list(arr.shape[:3])}
    if dimension in {"3D", "4D"} and arr.ndim >= 3:
        return {"shape_zyx": list(arr.shape[:3])}
    return {"shape_hw": list(arr.shape[:2])}


def _bbox(mask: np.ndarray) -> list[int] | None:
    pos = np.argwhere(mask > 0)
    if pos.size == 0:
        return None
    lo = pos.min(axis=0).tolist()
    hi = pos.max(axis=0).tolist()
    return lo + hi


def _valid_indices(mask: np.ndarray, schema: DatasetSchema) -> list[int]:
    if mask.ndim < 3:
        return []
    cfg = schema.valid_slice or {}
    axis_name = cfg.get("axis", "z")
    # Canonical volume order is ZYX, so z=0, y=1, x=2.
    axis = {"z": 0, "y": 1, "x": 2}.get(axis_name, 0)
    axis = int(max(0, min(axis, mask.ndim - 1)))
    min_pixels = int(cfg.get("min_foreground_pixels", 1))
    moved = np.moveaxis(mask, axis, 0)
    counts = moved.reshape(moved.shape[0], -1).sum(axis=1)
    return np.where(counts >= min_pixels)[0].astype(int).tolist()


def _quality_flags(mask: np.ndarray, schema: DatasetSchema) -> tuple[list[str], bool]:
    flags: list[str] = []
    qc = schema.quality_control or {}
    fg = float((mask > 0).sum())
    ratio = fg / float(mask.size) if mask.size else 0.0
    if fg == 0:
        flags.append("empty_foreground")
    warn_large = qc.get("warning_foreground_ratio") or qc.get("large_foreground_ratio")
    if warn_large is not None and ratio > float(warn_large):
        flags.append("large_foreground")
    suspicious = qc.get("suspicious_foreground_ratio")
    if suspicious is not None and ratio > float(suspicious):
        flags.append("suspicious_foreground")
    exclude = "empty_foreground" in flags
    if qc.get("exclude_suspicious_foreground", False):
        exclude = exclude or ("suspicious_foreground" in flags)
    return flags, exclude


def _tasks_for_label(label: np.ndarray, schema: DatasetSchema) -> dict[str, Any]:
    tasks = {}
    for task_name, task_cfg in schema.derived_labels.items():
        rule = task_cfg.get("rule", task_cfg)
        mask = apply_label_rule(label, rule)
        flags, exclude = _quality_flags(mask, schema)
        stats = {
            "foreground_pixels": int(mask.sum()),
            "foreground_ratio": float(mask.sum() / mask.size) if mask.size else 0.0,
        }
        tasks[task_name] = {
            "label_rule": rule,
            "valid_slices": _valid_indices(mask, schema),
            "bbox": _bbox(mask),
            "foreground_stats": stats,
            "quality_flags": flags,
            "exclude_from_eval": exclude,
        }
    return tasks


def convert_case(
    schema: DatasetSchema,
    paths: ProjectPaths,
    image_path: Path,
    label_path: Path | None,
    case_id: str,
) -> dict[str, Any]:
    raw_image = read_image(image_path, as_label=False, key=schema.raw.get("mat_image_key"))
    if schema.raw.get("mat_dimension_order"):
        image = _read_mat_volume(
            schema,
            image_path,
            key=schema.raw.get("mat_image_key"),
            as_label=False,
        )
    else:
        image = raw_image
    if is_nifti(image_path) and schema.dimension in {"3D", "4D"}:
        image = read_nifti_ras_radiology(image_path, as_label=False)
    if label_path and schema.raw.get("mat_dimension_order"):
        label_rec = _read_mat_volume(
            schema,
            label_path,
            key=schema.raw.get("mat_label_key"),
            as_label=True,
        )
    else:
        label_rec = read_image(label_path, as_label=True, key=schema.raw.get("mat_label_key")) if label_path else None
    mat_label_keys = schema.raw.get("mat_label_keys") or {}
    if label_path and mat_label_keys:
        label_rec = read_image(label_path, as_label=True, key=next(iter(mat_label_keys.values())))
        label_arr_multi = np.zeros_like(label_rec.array, dtype=np.int32)
        for idx, key in enumerate(mat_label_keys.values(), start=1):
            part = read_image(label_path, as_label=True, key=key).array
            label_arr_multi[part > 0] = idx
        label_rec = ImageRecord(
            array=label_arr_multi,
            path=Path(label_path),
            affine=label_rec.affine,
            spacing=label_rec.spacing,
            header=label_rec.header,
            metadata={"mat_label_keys": mat_label_keys},
        )
    elif label_path and is_nifti(label_path):
        label_rec = read_nifti_ras_radiology(label_path, as_label=True)

    img_ext = _canonical_ext(schema, label=False)
    lab_ext = _canonical_ext(schema, label=True)
    image_out = paths.canonical / "images" / schema.dataset_name / f"{case_id}{img_ext}"
    label_out = paths.canonical / "labels" / schema.dataset_name / f"{case_id}{lab_ext}"

    write_image(image_out, image.array, reference=image, dtype=schema.canonical.get("image_dtype"))

    label_arr = None
    if label_rec is not None:
        label_arr = rgb_to_index(label_rec.array, schema.rgb_label_mapping)
        label_arr = remap_labels(label_arr, schema.label_mapping)
        if image.array.shape != label_arr.shape:
            raise ValueError(
                f"{schema.dataset_name}/{case_id}: image/label shape mismatch after canonicalization: "
                f"{image.array.shape} vs {label_arr.shape}"
            )
        if schema.raw.get("mat_dimension_order"):
            label_values = set(int(v) for v in np.unique(label_arr))
            if not label_values.issubset({0, 1}):
                raise ValueError(
                    f"{schema.dataset_name}/{case_id}: configured MAT binary label has values "
                    f"{sorted(label_values)}, expected only 0 and 1"
                )
        write_image(label_out, label_arr, reference=label_rec if is_nifti(label_path) else image, dtype=schema.canonical.get("label_dtype", "uint8"))

    shape_info = _record_shape(image.array, schema.dimension)
    patient_id = case_id
    patient_id_source = "case_id"
    canonical_shape = list(image.array.shape)
    raw_shape = list(raw_image.array.shape)
    if label_arr is not None:
        raw_shape = list(raw_image.array.shape)
    dim_order = str((image.metadata or {}).get("dimension_order") or ("CZYX" if schema.dimension == "4D" else ("ZYX" if schema.dimension == "3D" else "HWC/HW")))
    orientation = (image.metadata or {}).get("orientation")
    channel_names = None
    if schema.image_channels:
        channel_names = schema.image_channels.get("canonical_order")
    record: dict[str, Any] = {
        "sample_id": f"{schema.dataset_name}_{case_id}",
        "dataset": schema.dataset_name,
        "modality": schema.modality,
        "dimension": schema.dimension,
        "patient_id": patient_id,
        "patient_id_source": patient_id_source,
        "case_id": case_id,
        "image_id": case_id,
        "volume_id": case_id,
        "original_case_id": case_id,
        "image_paths": {"default": str(image_out.relative_to(paths.base_dir))},
        "label_path": str(label_out.relative_to(paths.base_dir)) if label_arr is not None else None,
        **shape_info,
        "spacing": list(image.spacing) if image.spacing else None,
        "orientation": orientation,
        "dimension_order": dim_order,
        "affine_available": image.affine is not None,
        "image_channels": dict(schema.image_channels) if schema.image_channels else None,
        "channel_names": channel_names,
        "tasks": _tasks_for_label(label_arr, schema) if label_arr is not None else {},
        "raw_provenance": {
            "raw_image_path": str(Path(image_path).relative_to(paths.base_dir)) if str(image_path).startswith(str(paths.base_dir)) else str(image_path),
            "raw_label_path": str(Path(label_path).relative_to(paths.base_dir)) if label_path and str(label_path).startswith(str(paths.base_dir)) else (str(label_path) if label_path else None),
            "canonical_image_path": str(image_out.relative_to(paths.base_dir)),
            "canonical_label_path": str(label_out.relative_to(paths.base_dir)) if label_arr is not None else None,
        },
        "metadata_row": {
            "dataset_name": schema.dataset_name,
            "patient_id": patient_id,
            "patient_id_source": patient_id_source,
            "case_id": case_id,
            "image_id": case_id,
            "volume_id": case_id,
            "raw_image_path": str(Path(image_path).relative_to(paths.base_dir)) if str(image_path).startswith(str(paths.base_dir)) else str(image_path),
            "raw_label_path": str(Path(label_path).relative_to(paths.base_dir)) if label_path and str(label_path).startswith(str(paths.base_dir)) else (str(label_path) if label_path else None),
            "canonical_image_path": str(image_out.relative_to(paths.base_dir)),
            "canonical_label_path": str(label_out.relative_to(paths.base_dir)) if label_arr is not None else None,
            "modality": schema.modality,
            "dimension": schema.dimension,
            "dimension_order": dim_order,
            "channel_names": channel_names,
            "image_format_raw": schema.raw.get("image_format") or Path(image_path).suffix.lstrip("."),
            "label_format_raw": schema.raw.get("label_format") or (Path(label_path).suffix.lstrip(".") if label_path else None),
            "image_format_canonical": schema.canonical.get("image_format"),
            "label_format_canonical": schema.canonical.get("label_format"),
            "raw_shape": raw_shape,
            "canonical_shape": canonical_shape,
            "spacing": list(image.spacing) if image.spacing else None,
            "orientation": orientation,
            "affine_available": image.affine is not None,
            "label_dtype": schema.canonical.get("label_dtype", "uint8"),
            "raw_label_values": list(schema.label_mapping.keys()),
            "canonical_label_values": list(schema.canonical_labels.keys()),
            "conversion_status": "ok" if label_arr is not None else "missing_label",
            "quality_flags": "",
            "error_message": "",
        },
    }
    return record


def _write_reports(paths: ProjectPaths, dataset_name: str, records: list[dict[str, Any]]) -> None:
    val_dir = paths.reports / "validation"
    fg_dir = paths.reports / "foreground_stats"
    val_dir.mkdir(parents=True, exist_ok=True)
    fg_dir.mkdir(parents=True, exist_ok=True)

    errors = []
    fg_rows = []
    for rec in records:
        if not rec.get("label_path"):
            errors.append({"case_id": rec["original_case_id"], "error": "missing_label"})
        for task, task_rec in rec.get("tasks", {}).items():
            fg_rows.append(
                {
                    "sample_id": rec["sample_id"],
                    "case_id": rec["original_case_id"],
                    "dataset": rec["dataset"],
                    "task": task,
                    "foreground_pixels": task_rec["foreground_stats"]["foreground_pixels"],
                    "foreground_ratio": task_rec["foreground_stats"]["foreground_ratio"],
                    "quality_flags": "|".join(task_rec.get("quality_flags", [])),
                    "exclude_from_eval": task_rec.get("exclude_from_eval", False),
                }
            )

    with (val_dir / f"{dataset_name}_error_cases.json").open("w", encoding="utf-8") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)

    with (fg_dir / f"{dataset_name}_foreground_stats.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["sample_id", "case_id", "dataset", "task", "foreground_pixels", "foreground_ratio", "quality_flags", "exclude_from_eval"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fg_rows)


def _write_metadata_csv(paths: ProjectPaths, dataset_name: str, records: list[dict[str, Any]]) -> Path:
    metadata_dir = paths.canonical / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    out_path = metadata_dir / f"{dataset_name}.csv"
    fieldnames = [
        "dataset_name",
        "patient_id",
        "patient_id_source",
        "case_id",
        "image_id",
        "volume_id",
        "raw_image_path",
        "raw_label_path",
        "canonical_image_path",
        "canonical_label_path",
        "modality",
        "dimension",
        "dimension_order",
        "channel_names",
        "image_format_raw",
        "label_format_raw",
        "image_format_canonical",
        "label_format_canonical",
        "raw_shape",
        "canonical_shape",
        "spacing",
        "orientation",
        "affine_available",
        "label_dtype",
        "raw_label_values",
        "canonical_label_values",
        "conversion_status",
        "quality_flags",
        "error_message",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = dict(rec.get("metadata_row") or {})
            if rec.get("error"):
                row["conversion_status"] = "error"
                row["error_message"] = rec["error"]
            for key in ("raw_shape", "canonical_shape", "spacing", "raw_label_values", "canonical_label_values"):
                if key in row and row[key] is not None:
                    row[key] = json.dumps(row[key], ensure_ascii=False)
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return out_path


def convert_dataset(
    schema: DatasetSchema,
    base_dir: str | Path,
    manifest_name: str | None = None,
    repo_root: str | Path | None = None,
    *,
    max_cases: int | None = None,
    require_foreground: bool = True,
) -> Path:
    paths = ensure_layout(base_dir, repo_root=repo_root)
    pairs = scan_pairs(schema, paths)
    if not pairs:
        raise ValueError(
            f"{schema.dataset_name}: no raw image/label pairs found; refusing to overwrite canonical manifest with empty output"
        )
    if max_cases is None:
        selected_pairs = pairs
    else:
        selected_pairs = select_pairs(
            pairs,
            schema,
            max_cases=max_cases,
            require_foreground=require_foreground,
        )
    if not selected_pairs:
        raise ValueError(
            f"{schema.dataset_name}: no selected cases after foreground filtering; refusing to overwrite canonical manifest with empty output"
        )
    records = []
    for image_path, label_path, case_id in selected_pairs:
        try:
            records.append(convert_case(schema, paths, image_path, label_path, case_id))
        except Exception as exc:
            records.append(
                {
                    "sample_id": f"{schema.dataset_name}_{case_id}",
                    "dataset": schema.dataset_name,
                    "modality": schema.modality,
                    "dimension": schema.dimension,
                    "patient_id": case_id,
                    "patient_id_source": "case_id",
                    "case_id": case_id,
                    "original_case_id": case_id,
                    "image_paths": {},
                    "label_path": None,
                    "tasks": {},
                    "raw_provenance": {"raw_image_path": str(image_path), "raw_label_path": str(label_path) if label_path else None},
                    "error": str(exc),
                    "metadata_row": {
                        "dataset_name": schema.dataset_name,
                        "patient_id": case_id,
                        "patient_id_source": "case_id",
                        "case_id": case_id,
                        "image_id": case_id,
                        "volume_id": case_id,
                        "raw_image_path": str(image_path),
                        "raw_label_path": str(label_path) if label_path else None,
                        "conversion_status": "error",
                        "error_message": str(exc),
                    },
                }
            )
    manifest_path = paths.manifests / (manifest_name or f"{schema.dataset_name}.jsonl")
    ManifestStore(manifest_path).write(records)
    _write_metadata_csv(paths, schema.dataset_name, records)
    _write_reports(paths, schema.dataset_name, records)
    return manifest_path
