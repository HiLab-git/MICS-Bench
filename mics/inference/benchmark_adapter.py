from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
import torch.nn.functional as F
from mics.core.config import DEFAULT_CONFIG_PATH, load_mics_config
from mics.core.paths import ProjectPaths, load_yaml, resolve_config_path, resolve_path
from mics.data.episodes import Episode, EpisodeStore, build_auto_episodes
from mics.data.input_channels import extract_canonical_slice, resolve_input_channel_metadata
from mics.data.io import read_image
from mics.data.manifest import ManifestStore
from mics.data.rules import apply_label_rule
from mics.data.schema import load_schema
from mics.evaluation.metrics import calculate_seg_metrics
from mics.feature_extractors.config import ModelRegistry
from mics.inference.prediction_io import PredictionWriter, _append_jsonl
from mics.task_heads.prototype_match import prototype_similarity_maps_from_prototypes
from mics.inference.tta_runtime import parse_tta_transform
from mics.transforms.runtime import RuntimeTransform
from mics.transforms.tta_transforms import IdentityTransform, TTATransform


MODEL_ALIASES = [
    "vit",
    "deit",
    "dino",
    "dinov2",
    "dinov3",
    "sam3",
    "raddino",
    "clip",
    "biomedclip",
    "siglip",
    "siglip2",
    "medsiglip",
    "blip",
    "blip2",
    "sam",
    "medsam",
    "sam2",
    "medsam2",
]


class EmptyEvaluationSlicesError(ValueError):
    """Raised when a volume episode has no valid metric region."""


def _extract_slice(
    array: np.ndarray,
    slice_idx: int | None,
    channel_indices: list[int] | None = None,
) -> np.ndarray:
    return extract_canonical_slice(array, slice_idx, channel_indices=channel_indices)


def _is_volume_label(label) -> bool:
    path = str(label.path).lower()
    if path.endswith((".nii", ".nii.gz")):
        return label.array.ndim >= 3
    return label.array.ndim >= 3 and not (label.array.ndim == 3 and label.array.shape[-1] in (1, 3, 4))


def _unique_valid_slices(values: list[int] | None, depth: int) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for value in values or []:
        z = int(value)
        if 0 <= z < depth and z not in seen:
            out.append(z)
            seen.add(z)
    return out


def _select_center_slices(valid_slices: list[int], center: int | None, max_slices: int) -> list[int]:
    if max_slices <= 0 or len(valid_slices) <= max_slices:
        return list(valid_slices)
    if center is None:
        center = valid_slices[len(valid_slices) // 2]
    ranked = sorted(valid_slices, key=lambda z: (abs(int(z) - int(center)), int(z)))
    selected = sorted(ranked[:max_slices])
    return selected


def _select_evenly_spaced_slices(valid_slices: list[int], max_slices: int) -> list[int]:
    if max_slices <= 0 or len(valid_slices) <= max_slices:
        return list(valid_slices)
    if max_slices == 1:
        return [valid_slices[len(valid_slices) // 2]]
    last = len(valid_slices) - 1
    idxs: list[int] = []
    for i in range(max_slices):
        idx = int(round(i * last / (max_slices - 1)))
        idxs.append(max(0, min(idx, last)))
    # de-dup while keeping order
    uniq: list[int] = []
    seen: set[int] = set()
    for idx in idxs:
        if idx not in seen:
            seen.add(idx)
            uniq.append(idx)
    return [valid_slices[i] for i in uniq]


def _limit_query_slices(
    valid_slices: list[int],
    *,
    center: int | None,
    max_slices: int,
    policy: str,
) -> list[int]:
    if max_slices <= 0:
        return list(valid_slices)
    if policy == "all":
        return list(valid_slices)
    if policy == "evenly":
        return _select_evenly_spaced_slices(valid_slices, max_slices)
    if policy == "first":
        return list(valid_slices[:max_slices])
    # default center
    return _select_center_slices(valid_slices, center, max_slices)


def _query_slices_for_volume(ep: Episode, label, debug_cfg: dict[str, Any] | None) -> list[int]:
    depth = int(label.array.shape[0])
    valid_slices = _unique_valid_slices(ep.query.get("valid_slices") or [], depth)
    if not valid_slices:
        slice_idx = ep.query.get("slice_idx")
        valid_slices = _unique_valid_slices([slice_idx], depth) if slice_idx is not None else [depth // 2]

    max_slices = 0
    policy = "all"
    if debug_cfg and debug_cfg.get("enabled"):
        max_slices = int(debug_cfg.get("max_query_slices_per_patient", 0) or 0)
        policy = str(debug_cfg.get("query_slice_sample_policy", "center")).strip().lower() or "center"
    if max_slices > 0:
        valid_slices = _limit_query_slices(
            valid_slices,
            center=ep.query.get("slice_idx"),
            max_slices=max_slices,
            policy=policy,
        )
    return valid_slices


def _assign_volume_slice(volume: np.ndarray, z: int, pred_2d: np.ndarray) -> None:
    if volume.ndim != 3:
        raise ValueError(f"3D volume merge expects a ZYX label volume, got shape {volume.shape}")
    if pred_2d.shape != volume[z, ...].shape:
        from mics.transforms.runtime import _resize_hw_np

        pred_2d = _resize_hw_np(pred_2d, volume[z, ...].shape)
    volume[z, ...] = pred_2d.astype(np.uint8, copy=False)


def _resolve_metric_names(cfg: dict[str, Any]) -> list[str]:
    eval_cfg = cfg.get("evaluation")
    if isinstance(eval_cfg, dict) and isinstance(eval_cfg.get("metrics"), list) and eval_cfg.get("metrics"):
        return [str(x).lower() for x in eval_cfg["metrics"]]
    return ["dice", "assd", "hd95"]


def _empty_metric_row(metric_names: list[str]) -> dict[str, str]:
    return {name: "" for name in metric_names}


def _mask_volume_to_eval_slices(volume: np.ndarray, eval_slices: list[int]) -> np.ndarray:
    masked = np.zeros_like(volume, dtype=volume.dtype)
    if eval_slices:
        masked[eval_slices, ...] = volume[eval_slices, ...]
    return masked


def _load_model(setup: dict[str, Any], model_cfg_filename: str | None):
    if setup.get("name") in ("sam3_concept_text", "medsam3_concept_text"):
        checkpoint_dir = ModelRegistry.get_declared_checkpoint_path(
            "sam3", model_cfg_filename or setup.get("model_cfg_filename", "models.yaml")
        )
        if setup["name"] == "medsam3_concept_text":
            from mics.task_heads.medsam3_adapter import build_model

            return build_model(setup["name"], checkpoint_dir / "sam3.pt",
                               str(setup.get("device", "cuda")), float(setup.get("confidence_threshold", 0.5)))
        from mics.task_heads.sam3_concept_text.sam3_concept import Sam3ConceptText as model_cls

        return model_cls(
            checkpoint=checkpoint_dir / "sam3.pt",
            device=str(setup.get("device", "cuda")),
        )

    from mics.feature_extractors import MICSTrainFreeSegmentationModel

    backbone = setup["name"] if "name" in setup else setup["backbone"]
    return MICSTrainFreeSegmentationModel(
        backbone_name=backbone,
        model_cfg_filename=model_cfg_filename or setup.get("model_cfg_filename", "models.yaml"),
        task_head=setup.get("task_head", "tf_seg"),
        backbone_config={"freeze_backbone": True, "input_normalization": "none"},
        task_head_config=setup.get("task_head_config", {}),
        device=str(setup.get("device", "cuda")),
    )


def _load_episode_item(
    item: dict[str, Any],
    paths: ProjectPaths,
    transform: RuntimeTransform,
    *,
    channel_indices: list[int] | None = None,
):
    image = read_image(paths.resolve(item["image_path"]), as_label=False)
    label = read_image(paths.resolve(item["label_path"]), as_label=True)
    slice_idx = item.get("slice_idx")
    image_array = _extract_slice(image.array, slice_idx, channel_indices=channel_indices)
    label_array = _extract_slice(label.array, slice_idx)
    mask = apply_label_rule(label_array, item.get("mask_rule"))
    image_t, image_state = transform.image(image_array)
    mask_t, mask_state = transform.mask(mask)
    return image_t, mask_t, image_state, mask_state, label


def _episode_query_key(ep: Episode, input_channel_metadata: dict[str, Any] | None = None) -> tuple[Any, ...]:
    q = ep.query
    channel_indices = tuple(input_channel_metadata.get("indices") or []) if input_channel_metadata else ()
    return (
        str(ep.dataset),
        str(ep.task),
        str(q.get("patient_id")),
        str(q.get("case_id")),
        str(q.get("image_path")),
        str(q.get("label_path")),
        str(q.get("mask_rule", ep.target_label_rule)),
        channel_indices,
    )


def _group_episodes_by_query(
    episodes: list[Episode],
    input_channel_metadata: dict[str, Any] | None = None,
) -> list[list[Episode]]:
    groups: OrderedDict[tuple[Any, ...], list[Episode]] = OrderedDict()
    for ep in episodes:
        groups.setdefault(_episode_query_key(ep, input_channel_metadata), []).append(ep)
    return list(groups.values())


def _precomputed_query_for_slice(
    *,
    query_item: dict[str, Any],
    image_ref,
    label_ref,
    transform: RuntimeTransform,
    q_transform: TTATransform,
    device: torch.device,
    channel_indices: list[int] | None,
) -> dict[str, Any]:
    slice_idx = query_item.get("slice_idx")
    z = int(slice_idx) if slice_idx is not None else None
    image_array = _extract_slice(image_ref.array, z, channel_indices=channel_indices)
    label_array = _extract_slice(label_ref.array, z)
    mask = apply_label_rule(label_array, query_item.get("mask_rule"))
    q_img, _ = transform.image(image_array)
    q_gt, q_mask_state = transform.mask(mask)
    q_img_aug = q_transform.apply_image(q_img.unsqueeze(0).to(device))
    return {
        "q_img": q_img,
        "q_gt": q_gt,
        "q_mask_state": q_mask_state,
        "q_img_aug": q_img_aug.detach().cpu(),
        "q_label": label_ref,
    }


def _encode_volume_query_features_once(
    *,
    model,
    ep: Episode,
    paths: ProjectPaths,
    transform: RuntimeTransform,
    device: torch.device,
    label_ref,
    eval_slices: list[int],
    stability_cfg: dict[str, Any] | None,
    input_channel_metadata: dict[str, Any] | None,
    query_batch_size: int,
) -> dict[int, dict[str, Any]]:
    image_abs = paths.resolve(ep.query.get("image_path"))
    if image_abs is None or not eval_slices:
        return {}
    image_ref = read_image(image_abs, as_label=False)
    channel_indices = list(input_channel_metadata.get("indices") or []) if input_channel_metadata else None
    stab = stability_cfg or {}
    q_transform: TTATransform = stab.get("query_transform") or IdentityTransform()
    precomputed: dict[int, dict[str, Any]] = {}
    batch_items: list[tuple[int, torch.Tensor]] = []

    def flush_batch() -> None:
        if not batch_items:
            return
        images = torch.cat([item[1] for item in batch_items], dim=0)
        _cuda_sync_if_needed(device)
        features = model.feature_extractor(images)
        _cuda_sync_if_needed(device)
        for idx, (z, _) in enumerate(batch_items):
            precomputed[int(z)]["query_features"] = features[idx : idx + 1].detach().cpu()
        batch_items.clear()

    with torch.no_grad():
        for z in eval_slices:
            query_item = dict(ep.query)
            query_item["slice_idx"] = int(z)
            item = _precomputed_query_for_slice(
                query_item=query_item,
                image_ref=image_ref,
                label_ref=label_ref,
                transform=transform,
                q_transform=q_transform,
                device=device,
                channel_indices=channel_indices,
            )
            precomputed[int(z)] = item
            batch_items.append((int(z), item["q_img_aug"].to(device)))
            if len(batch_items) >= max(1, int(query_batch_size or 1)):
                flush_batch()
        flush_batch()
    return precomputed


def _encode_query_feature_once(
    *,
    model,
    ep: Episode,
    paths: ProjectPaths,
    transform: RuntimeTransform,
    device: torch.device,
    label_ref,
    stability_cfg: dict[str, Any] | None,
    input_channel_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    image_abs = paths.resolve(ep.query.get("image_path"))
    if image_abs is None:
        return {}
    image_ref = read_image(image_abs, as_label=False)
    channel_indices = list(input_channel_metadata.get("indices") or []) if input_channel_metadata else None
    stab = stability_cfg or {}
    q_transform: TTATransform = stab.get("query_transform") or IdentityTransform()
    query_item = dict(ep.query)
    item = _precomputed_query_for_slice(
        query_item=query_item,
        image_ref=image_ref,
        label_ref=label_ref,
        transform=transform,
        q_transform=q_transform,
        device=device,
        channel_indices=channel_indices,
    )
    with torch.no_grad():
        _cuda_sync_if_needed(device)
        item["query_features"] = model.feature_extractor(item["q_img_aug"].to(device)).detach().cpu()
        _cuda_sync_if_needed(device)
    return item


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _cuda_sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device=device)


class QueryFeatureCache:
    def __init__(
        self,
        *,
        enabled: bool = True,
        mode: str = "memory_lru",
        max_entries: int = 16,
        disk_dtype: str = "float16",
        max_gb: float | None = None,
        cleanup_after_task: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.mode = str(mode or "memory_lru").lower()
        if self.mode not in {"memory_lru", "disk", "disabled"}:
            self.mode = "memory_lru"
        if self.mode == "disabled":
            self.enabled = False
        self.max_entries = max(1, int(max_entries or 16))
        self.disk_dtype = str(disk_dtype or "float16").lower()
        self.max_gb = float(max_gb) if max_gb not in (None, "", 0) else None
        self.cleanup_after_task = bool(cleanup_after_task)
        self._mem: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._disk_bytes_by_dir: dict[str, int] = {}
        self._disk_disabled_by_dir: set[str] = set()

    @property
    def mode_label(self) -> str:
        return "disabled" if not self.enabled else self.mode

    def _to_disk_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.disk_dtype in {"float16", "fp16", "half"}:
            return tensor.to(dtype=torch.float16)
        if self.disk_dtype in {"bfloat16", "bf16"}:
            return tensor.to(dtype=torch.bfloat16)
        return tensor.to(dtype=torch.float32)

    def _mem_get(self, key: str) -> torch.Tensor | None:
        value = self._mem.pop(key, None)
        if value is not None:
            self._mem[key] = value
        return value

    def _mem_put(self, key: str, value: torch.Tensor) -> None:
        self._mem[key] = value.detach().cpu()
        self._mem.move_to_end(key)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)

    def _can_write_disk(self, cache_path: Path) -> bool:
        if self.max_gb is None:
            return True
        task_dir = str(cache_path.parent)
        if task_dir in self._disk_disabled_by_dir:
            return False
        if task_dir not in self._disk_bytes_by_dir:
            total = 0
            if cache_path.parent.exists():
                for f in cache_path.parent.glob("*.pt"):
                    try:
                        total += int(f.stat().st_size)
                    except Exception:
                        continue
            self._disk_bytes_by_dir[task_dir] = total
        return self._disk_bytes_by_dir[task_dir] <= int(self.max_gb * (1024**3))

    def mark_disk_write(self, cache_path: Path) -> None:
        task_dir = str(cache_path.parent)
        if self.max_gb is None:
            return
        try:
            size = int(cache_path.stat().st_size)
        except Exception:
            return
        self._disk_bytes_by_dir[task_dir] = self._disk_bytes_by_dir.get(task_dir, 0) + size
        if self._disk_bytes_by_dir[task_dir] > int(self.max_gb * (1024**3)):
            self._disk_disabled_by_dir.add(task_dir)


def _query_feature_cache_task_dir(
    paths: ProjectPaths,
    encoder_fingerprint: str,
    dataset: str,
    task: str,
) -> Path:
    return paths.runtime_cache / "query_features" / encoder_fingerprint / dataset / task


def _query_feature_cache_cfg(runtime_cfg: dict[str, Any], experiment_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "enabled": True,
        "mode": "memory_lru",
        "max_entries": 16,
        "disk_dtype": "float16",
        "max_gb": None,
        "cleanup_after_task": True,
    }
    runtime_section = runtime_cfg.get("query_feature_cache")
    if isinstance(runtime_section, dict):
        cfg.update(runtime_section)
    exp_section = experiment_cfg.get("query_feature_cache")
    if isinstance(exp_section, dict):
        cfg.update(exp_section)
    return cfg


def _query_batch_size_cfg(runtime_cfg: dict[str, Any], experiment_cfg: dict[str, Any]) -> int:
    value = runtime_cfg.get("query_batch_size", 1)
    if "query_batch_size" in experiment_cfg:
        value = experiment_cfg.get("query_batch_size", value)
    try:
        return max(1, int(value or 1))
    except (TypeError, ValueError):
        return 1




def _normalize_modality(modality: str | None) -> str:
    return str(modality or "").strip().lower()


def _validate_intensity_rules_dataset_names(paths: ProjectPaths, rules: dict[str, Any]) -> None:
    known = set()
    schema_dir = paths.config_root / "01schemas"
    if schema_dir.exists():
        for p in sorted(schema_dir.glob("*.yaml")):
            try:
                cfg = load_yaml(p)
            except Exception:
                continue
            name = cfg.get("dataset_name")
            if name:
                known.add(str(name))
    for rule in list(rules.get("rules", []) if isinstance(rules, dict) else []):
        datasets = rule.get("datasets")
        if datasets in (None, "", []):
            continue
        if not isinstance(datasets, list):
            raise ValueError(f"intensity_preprocess rule datasets must be list/null, got: {datasets}")
        unknown = [str(x) for x in datasets if str(x) not in known]
        if unknown:
            raise ValueError(f"Unknown dataset_name in intensity_preprocess: {unknown}")


def _load_intensity_preprocess_rules(paths: ProjectPaths, runtime_cfg: dict[str, Any]) -> dict[str, Any]:
    ref = runtime_cfg.get("intensity_preprocess")
    if isinstance(ref, dict):
        rules = ref.get("intensity_preprocess", ref)
    elif isinstance(ref, str) and ref.strip():
        cfg_path = resolve_config_path(ref, paths.repo_root or paths.config_root)
        if cfg_path is None or not cfg_path.exists():
            raise FileNotFoundError(f"intensity_preprocess config not found: {ref}")
        rules = load_yaml(cfg_path).get("intensity_preprocess", {})
    else:
        return {}
    if not isinstance(rules, dict):
        raise ValueError("intensity_preprocess must resolve to a mapping")
    _validate_intensity_rules_dataset_names(paths, rules)
    return rules


def _modality_matches(rule_modality: Any, schema_modality: str) -> bool:
    target = _normalize_modality(schema_modality)
    if isinstance(rule_modality, (list, tuple)):
        return target in {_normalize_modality(m) for m in rule_modality}
    return _normalize_modality(rule_modality) == target


def _resolve_intensity_spec_for_dataset(
    *,
    dataset_name: str,
    modality: str,
    runtime_cfg: dict[str, Any],
    rules: dict[str, Any],
) -> dict[str, Any] | None:
    normalization = str(runtime_cfg.get("normalization", "minmax"))
    if normalization != "modality_preprocess":
        return {
            "id": f"normalization_{normalization}",
            "mode": normalization,
            "range": None,
            "matched_by": "runtime_normalization",
        }
    if not rules:
        return {"id": "global_minmax", "mode": "minmax", "range": None, "matched_by": "fallback_default"}
    dataset = str(dataset_name)
    schema_modality = str(modality)
    candidates = list(rules.get("rules") or [])
    # 1) dataset exact match
    for rule in candidates:
        datasets = rule.get("datasets")
        if isinstance(datasets, list) and dataset in {str(x) for x in datasets}:
            return {
                "id": str(rule.get("id", f"{dataset}_rule")),
                "mode": str(rule.get("mode", "minmax")),
                "range": rule.get("range"),
                "matched_by": "dataset",
            }
    # 2) modality match
    for rule in candidates:
        datasets = rule.get("datasets")
        if isinstance(datasets, list) and dataset not in {str(x) for x in datasets}:
            continue
        if _modality_matches(rule.get("modality"), schema_modality):
            return {
                "id": str(rule.get("id", f"{_normalize_modality(schema_modality)}_rule")),
                "mode": str(rule.get("mode", "minmax")),
                "range": rule.get("range"),
                "matched_by": "modality",
            }
    # 3) default
    default = rules.get("default") if isinstance(rules.get("default"), dict) else {}
    if default:
        return {
            "id": str(default.get("id", "global_minmax")),
            "mode": str(default.get("mode", "minmax")),
            "range": default.get("range"),
            "matched_by": "default",
        }
    return {"id": "global_minmax", "mode": "minmax", "range": None, "matched_by": "fallback_default"}


def _build_query_feature_key_payload(
    *,
    ep: Episode,
    query_item: dict[str, Any],
    q_img_aug: torch.Tensor,
    encoder_fingerprint: str,
    q_transform_meta: dict[str, Any],
    transform: RuntimeTransform,
    paths: ProjectPaths,
    input_channel_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_image_abs = paths.resolve(query_item.get("image_path"))
    query_label_abs = paths.resolve(query_item.get("label_path"))
    payload = {
        "encoder_fingerprint": encoder_fingerprint,
        "dataset": ep.dataset,
        "task": ep.task,
        "query_patient_id": str(query_item.get("patient_id")),
        "query_case_id": str(query_item.get("case_id")),
        "query_slice_idx": query_item.get("slice_idx"),
        "image_path": str(query_item.get("image_path")),
        "label_path": str(query_item.get("label_path")),
        "source_image_fingerprint": _path_stat_fingerprint(query_image_abs),
        "source_label_fingerprint": _path_stat_fingerprint(query_label_abs),
        "query_transform": q_transform_meta,
        "runtime_normalization": transform.cfg.get("normalization"),
        "runtime_intensity_spec": transform.cfg.get("intensity_spec"),
        "encoder_input_hw": [int(x) for x in q_img_aug.shape[-2:]],
    }
    if input_channel_metadata:
        payload["input_channel_indices"] = list(input_channel_metadata.get("indices") or [])
        payload["input_channel_names"] = list(input_channel_metadata.get("names") or [])
        payload["input_channel_source"] = input_channel_metadata.get("source")
    return payload


def _maybe_export_vis_features(
    *,
    feature_export_root: Path | None,
    ep: Episode,
    support_proto_t: torch.Tensor,
    query_features_for_export: torch.Tensor | None,
    save_foreground: bool,
    save_background: bool,
    query_slice_idx: int | None,
) -> dict[str, str]:
    if feature_export_root is None:
        return {}
    out_dir = (
        feature_export_root
        / str(ep.dataset)
        / str(ep.task)
        / str(ep.query.get("case_id"))
        / str(ep.episode_id or "episode_unknown")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}
    suffix = f"_z{int(query_slice_idx)}" if query_slice_idx is not None else ""
    if save_foreground:
        fg_path = out_dir / f"foreground_support_prototypes{suffix}.npy"
        np.save(fg_path, support_proto_t.detach().cpu().numpy())
        exported["foreground_feature_path"] = str(fg_path)
    if save_background and query_features_for_export is not None:
        # v1 background proxy: global pooled query feature vector.
        bg = query_features_for_export.detach().mean(dim=(0, 2, 3)).cpu().numpy()
        bg_path = out_dir / f"background_query_feature{suffix}.npy"
        np.save(bg_path, bg)
        exported["background_feature_path"] = str(bg_path)
    return exported


def _maybe_export_simmaps(
    *,
    simmap_export_root: Path | None,
    ep: Episode,
    simmap_fg,
    simmap_bg,
    simmap_metadata: dict[str, Any] | None,
    save_foreground: bool,
    save_background: bool,
    query_slice_idx: int | None,
) -> dict[str, Any]:
    if simmap_export_root is None:
        return {}
    out_dir = (
        simmap_export_root
        / str(ep.dataset)
        / str(ep.task)
        / str(ep.query.get("case_id"))
        / str(ep.episode_id or "episode_unknown")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Any] = {}
    suffix = f"_z{int(query_slice_idx)}" if query_slice_idx is not None else ""
    fg_arr = (
        simmap_fg.detach().cpu().numpy().astype(np.float32, copy=False)
        if isinstance(simmap_fg, torch.Tensor)
        else np.asarray(simmap_fg, dtype=np.float32)
    )
    bg_arr = (
        simmap_bg.detach().cpu().numpy().astype(np.float32, copy=False)
        if isinstance(simmap_bg, torch.Tensor)
        else np.asarray(simmap_bg, dtype=np.float32)
    )
    if save_foreground:
        fg_path = out_dir / f"foreground_simmap{suffix}.npy"
        np.save(fg_path, fg_arr)
        exported["foreground_simmap_path"] = str(fg_path)
    if save_background:
        bg_path = out_dir / f"background_simmap{suffix}.npy"
        np.save(bg_path, bg_arr)
        exported["background_simmap_path"] = str(bg_path)
    if query_slice_idx is not None:
        exported["slice_idx"] = int(query_slice_idx)
    if isinstance(simmap_metadata, dict):
        exported.update(simmap_metadata)
    return exported


def _aggregate_per_shot_maps(per_shot_maps: torch.Tensor, strategy: str) -> torch.Tensor:
    # per_shot_maps: (1, K, h, w)
    maps = per_shot_maps.float()
    strategy_key = str(strategy or "mean").lower()
    if strategy_key == "max":
        return maps.max(dim=1)[0][0]
    if strategy_key == "weighted":
        weights = maps.mean(dim=(2, 3), keepdim=True)  # (1,K,1,1)
        weights = torch.softmax(weights, dim=1)
        return (maps * weights).sum(dim=1)[0]
    return maps.mean(dim=1)[0]


def _run_episode(
    model,
    ep: Episode,
    paths: ProjectPaths,
    transform: RuntimeTransform,
    device: torch.device,
    *,
    encoder_fingerprint: str,
    encoder_fingerprint_payload: dict[str, Any],
    cache_context: dict[str, Any] | None = None,
    query_slice_idx: int | None = None,
    stability_cfg: dict[str, Any] | None = None,
    metric_names: list[str] | None = None,
    feature_export_root: Path | None = None,
    simmap_export_root: Path | None = None,
    save_foreground: bool = False,
    save_background: bool = False,
    query_feature_cache: QueryFeatureCache | None = None,
    input_channel_metadata: dict[str, Any] | None = None,
    precomputed_query: dict[str, Any] | None = None,
    precomputed_shared_query_ms: float = 0.0,
):
    channel_indices = (
        list(input_channel_metadata.get("indices") or []) if input_channel_metadata else None
    )
    query_io_start = _now_ms()
    query_item = dict(ep.query)
    if query_slice_idx is not None:
        query_item["slice_idx"] = int(query_slice_idx)
    if precomputed_query is None:
        q_img, q_gt, _, q_mask_state, q_label = _load_episode_item(
            query_item,
            paths,
            transform,
            channel_indices=channel_indices,
        )
        query_io_ms = _now_ms() - query_io_start
    else:
        q_img = precomputed_query["q_img"]
        q_gt = precomputed_query["q_gt"]
        q_mask_state = precomputed_query["q_mask_state"]
        q_label = precomputed_query.get("q_label")
        query_io_ms = 0.0
    stab = stability_cfg or {}
    stability_setting = str(stab.get("stability_setting", "baseline"))
    q_transform: TTATransform = stab.get("query_transform") or IdentityTransform()
    s_transform: TTATransform = stab.get("support_transform") or IdentityTransform()
    q_transform_meta = (
        dict(stab.get("query_transform_meta", {}))
        if isinstance(stab.get("query_transform_meta"), dict)
        else q_transform.metadata()
    )
    s_transform_meta = (
        dict(stab.get("support_transform_meta", {}))
        if isinstance(stab.get("support_transform_meta"), dict)
        else s_transform.metadata()
    )
    start = time.time()
    support_io_ms = 0.0
    prototype_cache_ms = 0.0
    query_feature_cache_ms = 0.0
    query_encoder_ms = 0.0
    head_ms = 0.0
    export_ms = 0.0
    query_feature_cache_hit = False
    query_feature_cache_path = ""
    query_feature_cache_key = ""
    query_feature_cache_mode = (query_feature_cache.mode_label if query_feature_cache else "disk")
    with torch.no_grad():
        cache_hits = 0
        cache_misses = 0
        cache_paths: list[str] = []
        query_features_for_export: torch.Tensor | None = None
        fg_support_protos: list[torch.Tensor] = []
        bg_support_protos: list[torch.Tensor] = []
        for item in ep.support:
            image_abs = paths.resolve(item.get("image_path"))
            label_abs = paths.resolve(item.get("label_path"))
            key_payload = {
                "dataset": ep.dataset,
                "task": ep.task,
                "patient_id": str(item.get("patient_id")),
                "case_id": str(item.get("case_id")),
                "image_path": str(item.get("image_path")),
                "label_path": str(item.get("label_path")),
                "slice_idx": item.get("slice_idx"),
                "mask_rule": str(item.get("mask_rule")),
                "source_image_fingerprint": _path_stat_fingerprint(image_abs),
                "source_label_fingerprint": _path_stat_fingerprint(label_abs),
                "cache_context": cache_context or {},
                "stability_setting": stability_setting,
                "query_transform": q_transform_meta,
                "support_transform": s_transform_meta,
            }
            if input_channel_metadata:
                key_payload["input_channel_indices"] = list(input_channel_metadata.get("indices") or [])
                key_payload["input_channel_names"] = list(input_channel_metadata.get("names") or [])
                key_payload["input_channel_source"] = input_channel_metadata.get("source")
            role_to_path: dict[str, Path] = {}
            role_to_proto: dict[str, torch.Tensor] = {}
            missing_roles: list[str] = []
            for proto_role in ("foreground", "background"):
                role_payload = dict(key_payload)
                role_payload["prototype_role"] = proto_role
                cache_path = _prototype_cache_path(paths, encoder_fingerprint, ep.dataset, ep.task, role_payload)
                role_to_path[proto_role] = cache_path
                cache_paths.append(str(cache_path))
                if cache_path.exists():
                    cache_load_start = _now_ms()
                    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
                    prototype_cache_ms += _now_ms() - cache_load_start
                    proto = payload.get("prototype")
                    if isinstance(proto, torch.Tensor):
                        role_to_proto[proto_role] = proto.to(device)
                        cache_hits += 1
                    else:
                        missing_roles.append(proto_role)
                else:
                    missing_roles.append(proto_role)
            if missing_roles:
                support_io_start = _now_ms()
                s_img, s_mask, _, _, _ = _load_episode_item(
                    item,
                    paths,
                    transform,
                    channel_indices=channel_indices,
                )
                s_img_aug = s_transform.apply_image(s_img.unsqueeze(0).to(device))[0]
                s_mask_aug = s_transform.apply_mask(s_mask.unsqueeze(0).unsqueeze(0).to(device))[0, 0].float()
                support_io_ms += _now_ms() - support_io_start
                s_img_t = s_img_aug.unsqueeze(0)
                support_features = model.feature_extractor(s_img_t).unsqueeze(1)
                for proto_role in missing_roles:
                    proto_mask = s_mask_aug if proto_role == "foreground" else (1.0 - s_mask_aug).clamp(0.0, 1.0)
                    s_mask_t = proto_mask.unsqueeze(0).unsqueeze(0)
                    proto_build_start = _now_ms()
                    proto = model.task_head_module.build_support_prototypes(
                        support_features=support_features,
                        support_labels=s_mask_t,
                    )[0, 0]
                    role_to_proto[proto_role] = proto
                    cache_path = role_to_path[proto_role]
                    s_img_t = s_img_aug.unsqueeze(0)
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    role_payload = dict(key_payload)
                    role_payload["prototype_role"] = proto_role
                    torch.save(
                        {
                            "prototype": proto.detach().cpu(),
                            "prototype_role": proto_role,
                            "feature_hw": list(support_features.shape[-2:]),
                            "canonical_hw": list(s_mask_t.shape[-2:]),
                            "encoder_input_hw": list(s_img_t.shape[-2:]),
                            "support_patient_id": item.get("patient_id"),
                            "support_case_id": item.get("case_id"),
                            "support_slice_idx": item.get("slice_idx"),
                            "key_metadata": role_payload,
                            "encoder_fingerprint": encoder_fingerprint,
                            "encoder_fingerprint_payload": encoder_fingerprint_payload,
                        },
                        cache_path,
                    )
                    prototype_cache_ms += _now_ms() - proto_build_start
                    cache_misses += 1
            fg_support_protos.append(role_to_proto["foreground"])
            bg_support_protos.append(role_to_proto["background"])
        fg_support_proto_t = torch.stack(fg_support_protos, dim=0).unsqueeze(0)
        bg_support_proto_t = torch.stack(bg_support_protos, dim=0).unsqueeze(0)
        query_features: torch.Tensor | None = None
        query_target_dtype = fg_support_proto_t.dtype
        if precomputed_query is None:
            q_img_aug = q_transform.apply_image(q_img.unsqueeze(0).to(device))
            query_key_payload = _build_query_feature_key_payload(
                ep=ep,
                query_item=query_item,
                q_img_aug=q_img_aug,
                encoder_fingerprint=encoder_fingerprint,
                q_transform_meta=q_transform_meta,
                transform=transform,
                paths=paths,
                input_channel_metadata=input_channel_metadata,
            )
            query_feature_cache_key = _json_sha(query_key_payload)[:24]
            query_cache_path = _query_feature_cache_path(paths, encoder_fingerprint, ep.dataset, ep.task, query_key_payload)
            if query_feature_cache is not None and query_feature_cache.mode == "memory_lru":
                query_feature_cache_path = ""
            else:
                query_feature_cache_path = str(query_cache_path)
            if query_feature_cache is not None and query_feature_cache.enabled:
                q_cache_load_start = _now_ms()
                cached = query_feature_cache._mem_get(query_feature_cache_key)
                if cached is not None:
                    query_features = cached.to(device=device, dtype=query_target_dtype)
                    query_feature_cache_hit = True
                elif query_feature_cache.mode == "disk" and query_cache_path.exists():
                    query_payload = torch.load(query_cache_path, map_location="cpu", weights_only=False)
                    stored_key = str(query_payload.get("key_hash", ""))
                    stored_fp = str(query_payload.get("encoder_fingerprint", ""))
                    cached_features = query_payload.get("query_features")
                    if stored_key == query_feature_cache_key and stored_fp == encoder_fingerprint and isinstance(cached_features, torch.Tensor):
                        query_feature_cache._mem_put(query_feature_cache_key, cached_features)
                        query_features = cached_features.to(device=device, dtype=query_target_dtype)
                        query_feature_cache_hit = True
                query_feature_cache_ms += _now_ms() - q_cache_load_start
            elif query_cache_path.exists():
                q_cache_load_start = _now_ms()
                query_payload = torch.load(query_cache_path, map_location="cpu", weights_only=False)
                query_feature_cache_ms += _now_ms() - q_cache_load_start
                stored_key = str(query_payload.get("key_hash", ""))
                stored_fp = str(query_payload.get("encoder_fingerprint", ""))
                cached_features = query_payload.get("query_features")
                if stored_key == query_feature_cache_key and stored_fp == encoder_fingerprint and isinstance(cached_features, torch.Tensor):
                    query_features = cached_features.to(device=device, dtype=query_target_dtype)
                    query_feature_cache_hit = True
            if query_features is None:
                _cuda_sync_if_needed(device)
                query_encoder_start = _now_ms()
                query_features = model.feature_extractor(q_img_aug)
                _cuda_sync_if_needed(device)
                query_encoder_ms += _now_ms() - query_encoder_start
                q_cache_save_start = _now_ms()
                query_features_cpu = query_features.detach().cpu()
                if query_feature_cache is not None and query_feature_cache.enabled:
                    query_feature_cache._mem_put(query_feature_cache_key, query_features_cpu)
                    if query_feature_cache.mode == "disk" and query_feature_cache._can_write_disk(query_cache_path):
                        query_cache_path.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "query_features": query_feature_cache._to_disk_dtype(query_features_cpu),
                                "encoder_fingerprint": encoder_fingerprint,
                                "encoder_fingerprint_payload": encoder_fingerprint_payload,
                                "key_hash": query_feature_cache_key,
                                "key_metadata": query_key_payload,
                            },
                            query_cache_path,
                        )
                        query_feature_cache.mark_disk_write(query_cache_path)
                else:
                    query_cache_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "query_features": query_features_cpu,
                            "encoder_fingerprint": encoder_fingerprint,
                            "encoder_fingerprint_payload": encoder_fingerprint_payload,
                            "key_hash": query_feature_cache_key,
                            "key_metadata": query_key_payload,
                        },
                        query_cache_path,
                    )
                query_feature_cache_ms += _now_ms() - q_cache_save_start
        else:
            q_img_aug = precomputed_query["q_img_aug"].to(device=device)
            query_features = precomputed_query["query_features"].to(device=device, dtype=query_target_dtype)
            query_feature_cache_hit = True
            query_feature_cache_mode = "precomputed_memory"
            query_feature_cache_key = "precomputed_memory"
            query_feature_cache_path = ""
        query_features_for_export = query_features
        dummy_support_features = torch.empty(
            (1, fg_support_proto_t.shape[1], fg_support_proto_t.shape[2], 1, 1),
            device=device,
            dtype=query_features.dtype,
        )
        dummy_support_labels = torch.zeros(
            (1, fg_support_proto_t.shape[1], 1, 1),
            device=device,
            dtype=query_features.dtype,
        )
        _cuda_sync_if_needed(device)
        head_start = _now_ms()
        pred_fg = model.task_head_module(
            support_features=dummy_support_features,
            support_labels=dummy_support_labels,
            query_features=query_features,
            target_size=tuple(int(x) for x in q_img_aug.shape[-2:]),
            support_prototypes=fg_support_proto_t,
        )
        pred_bg = model.task_head_module(
            support_features=dummy_support_features,
            support_labels=dummy_support_labels,
            query_features=query_features,
            target_size=tuple(int(x) for x in q_img_aug.shape[-2:]),
            support_prototypes=bg_support_proto_t,
        )
        if pred_fg.ndim == 4:
            pred_fg_prob = pred_fg[0, 0].float()
        elif pred_fg.ndim == 3:
            pred_fg_prob = pred_fg[0].float()
        else:
            pred_fg_prob = pred_fg.float()
        if pred_bg.ndim == 4:
            pred_bg_prob = pred_bg[0, 0].float()
        elif pred_bg.ndim == 3:
            pred_bg_prob = pred_bg[0].float()
        else:
            pred_bg_prob = pred_bg.float()
        pred_fg_final = q_transform.invert_prediction(pred_fg_prob)
        pred_bg_final = q_transform.invert_prediction(pred_bg_prob)
        pred_fg_canonical = transform.inverse_map(pred_fg_final, q_mask_state)
        pred_bg_canonical = transform.inverse_map(pred_bg_final, q_mask_state)
        fg_lowres_shot = prototype_similarity_maps_from_prototypes(query_features, fg_support_proto_t)  # (1,K,h,w)
        bg_lowres_shot = prototype_similarity_maps_from_prototypes(query_features, bg_support_proto_t)  # (1,K,h,w)
        shot_strategy = getattr(model.task_head_module, "multi_shot_aggregation", "mean")
        pred_fg_lowres = _aggregate_per_shot_maps(fg_lowres_shot, shot_strategy)
        pred_bg_lowres = _aggregate_per_shot_maps(bg_lowres_shot, shot_strategy)
        _cuda_sync_if_needed(device)
        head_ms += _now_ms() - head_start
        export_start = _now_ms()
        exported_features = _maybe_export_vis_features(
            feature_export_root=feature_export_root,
            ep=ep,
            support_proto_t=fg_support_proto_t,
            query_features_for_export=query_features_for_export,
            save_foreground=bool(save_foreground),
            save_background=bool(save_background),
            query_slice_idx=query_slice_idx,
        )
        exported_simmaps = _maybe_export_simmaps(
            simmap_export_root=simmap_export_root,
            ep=ep,
            simmap_fg=pred_fg_lowres,
            simmap_bg=pred_bg_lowres,
            simmap_metadata={
                "simmap_space": "encoder_feature_grid",
                "feature_hw": [int(x) for x in pred_fg_lowres.shape[-2:]],
                "encoder_input_hw": [int(x) for x in q_img_aug.shape[-2:]],
                "canonical_hw": [int(x) for x in pred_fg_canonical.shape[-2:]],
                "query_transform": q_transform_meta,
                "letterbox": (
                    {
                        "original_hw": list(q_mask_state.letterbox.original_hw),
                        "content_hw": list(q_mask_state.letterbox.content_hw),
                        "canvas_hw": list(q_mask_state.letterbox.canvas_hw),
                        "pad_top": int(q_mask_state.letterbox.pad_top),
                        "pad_left": int(q_mask_state.letterbox.pad_left),
                    }
                    if q_mask_state.letterbox is not None
                    else None
                ),
            },
            save_foreground=bool(save_foreground),
            save_background=bool(save_background),
            query_slice_idx=query_slice_idx,
        )
        export_ms += _now_ms() - export_start
    latency_ms = (time.time() - start) * 1000.0 + float(precomputed_shared_query_ms or 0.0)

    pred_score_stack = np.stack([pred_bg_canonical, pred_fg_canonical], axis=0)
    pred_canonical_2d = pred_score_stack.argmax(axis=0).astype(np.uint8, copy=False)
    gt_2d = transform.inverse_mask(q_gt, q_mask_state)
    if tuple(pred_canonical_2d.shape[-2:]) != tuple(gt_2d.shape[-2:]):
        from mics.transforms.runtime import _resize_hw_np

        pred_canonical_2d = _resize_hw_np(pred_canonical_2d, tuple(int(x) for x in gt_2d.shape[-2:])).astype(
            np.uint8, copy=False
        )
    metrics = calculate_seg_metrics(pred_canonical_2d, gt_2d, spacing=(1.0, 1.0), metrics=metric_names)
    metadata = {
        "encoder_fingerprint": encoder_fingerprint,
        "prototype_cache_hits": cache_hits,
        "prototype_cache_misses": cache_misses,
        "prototype_cache_paths": cache_paths,
        "stability_setting": stability_setting,
        "query_transform": q_transform_meta,
        "support_transform": s_transform_meta,
        "prediction_fusion": "argmax_background_foreground",
        "feature_exports": exported_features,
        "simmap_exports": exported_simmaps,
        "intensity_spec": transform.cfg.get("intensity_spec"),
        "query_feature_cache_hit": query_feature_cache_hit,
        "query_feature_cache_mode": query_feature_cache_mode,
        "query_feature_cache_path": query_feature_cache_path,
        "query_feature_cache_key": query_feature_cache_key,
        "precomputed_shared_query_ms": round(float(precomputed_shared_query_ms or 0.0), 4),
        "timing_ms": {
            "query_io_ms": round(float(query_io_ms), 4),
            "support_io_ms": round(float(support_io_ms), 4),
            "prototype_cache_ms": round(float(prototype_cache_ms), 4),
            "query_feature_cache_ms": round(float(query_feature_cache_ms), 4),
            "query_encoder_ms": round(float(query_encoder_ms), 4),
            "head_ms": round(float(head_ms), 4),
            "export_ms": round(float(export_ms), 4),
            "total_inference_ms": round(float(latency_ms), 4),
        },
        "metric_backend": "pymic_style_scipy",
        "metric_spacing": [1.0, 1.0],
        "metric_region": "pixel_wise_2d",
    }
    if input_channel_metadata:
        metadata["input_channels"] = dict(input_channel_metadata)
    return pred_canonical_2d, metrics, latency_ms, q_label, metadata


def _prewarm_volume_query_feature_cache(
    *,
    model,
    ep: Episode,
    paths: ProjectPaths,
    transform: RuntimeTransform,
    device: torch.device,
    eval_slices: list[int],
    encoder_fingerprint: str,
    encoder_fingerprint_payload: dict[str, Any],
    stability_cfg: dict[str, Any] | None,
    query_feature_cache: QueryFeatureCache | None,
    input_channel_metadata: dict[str, Any] | None,
    query_batch_size: int,
) -> float:
    if query_batch_size <= 1:
        return 0.0
    if query_feature_cache is None or not query_feature_cache.enabled or query_feature_cache.mode != "disk":
        return 0.0
    if not eval_slices:
        return 0.0

    image_abs = paths.resolve(ep.query.get("image_path"))
    if image_abs is None:
        return 0.0

    prewarm_start = _now_ms()
    image_ref = read_image(image_abs, as_label=False)
    channel_indices = list(input_channel_metadata.get("indices") or []) if input_channel_metadata else None
    stab = stability_cfg or {}
    q_transform: TTATransform = stab.get("query_transform") or IdentityTransform()
    q_transform_meta = (
        dict(stab.get("query_transform_meta", {}))
        if isinstance(stab.get("query_transform_meta"), dict)
        else q_transform.metadata()
    )

    batch_items: list[tuple[str, Path, dict[str, Any], torch.Tensor]] = []

    def flush_batch() -> None:
        if not batch_items:
            return
        images = torch.cat([item[3] for item in batch_items], dim=0)
        _cuda_sync_if_needed(device)
        features = model.feature_extractor(images)
        _cuda_sync_if_needed(device)
        for idx, (cache_key, cache_path, key_payload, _) in enumerate(batch_items):
            feature_cpu = features[idx : idx + 1].detach().cpu()
            query_feature_cache._mem_put(cache_key, feature_cpu)
        batch_items.clear()

    with torch.no_grad():
        for z in eval_slices:
            query_item = dict(ep.query)
            query_item["slice_idx"] = int(z)
            image_array = _extract_slice(image_ref.array, int(z), channel_indices=channel_indices)
            q_img, _ = transform.image(image_array)
            q_img_t = q_img.unsqueeze(0).to(device)
            q_img_aug = q_transform.apply_image(q_img_t)
            key_payload = _build_query_feature_key_payload(
                ep=ep,
                query_item=query_item,
                q_img_aug=q_img_aug,
                encoder_fingerprint=encoder_fingerprint,
                q_transform_meta=q_transform_meta,
                transform=transform,
                paths=paths,
                input_channel_metadata=input_channel_metadata,
            )
            cache_key = _json_sha(key_payload)[:24]
            cache_path = _query_feature_cache_path(paths, encoder_fingerprint, ep.dataset, ep.task, key_payload)

            if query_feature_cache._mem_get(cache_key) is not None:
                continue
            if cache_path.exists():
                continue

            batch_items.append((cache_key, cache_path, key_payload, q_img_aug))
            if len(batch_items) >= query_batch_size:
                flush_batch()
        flush_batch()
    return _now_ms() - prewarm_start


def _run_volume_episode(
    model,
    ep: Episode,
    paths: ProjectPaths,
    transform: RuntimeTransform,
    device: torch.device,
    debug_cfg: dict[str, Any] | None,
    *,
    encoder_fingerprint: str,
    encoder_fingerprint_payload: dict[str, Any],
    cache_context: dict[str, Any] | None = None,
    stability_cfg: dict[str, Any] | None = None,
    metric_names: list[str] | None = None,
    feature_export_root: Path | None = None,
    simmap_export_root: Path | None = None,
    save_foreground: bool = False,
    save_background: bool = False,
    query_feature_cache: QueryFeatureCache | None = None,
    input_channel_metadata: dict[str, Any] | None = None,
    query_batch_size: int = 1,
    precomputed_features_by_slice: dict[int, dict[str, Any]] | None = None,
    precomputed_label_ref=None,
    precomputed_eval_slices: list[int] | None = None,
    precomputed_shared_query_ms: float = 0.0,
) -> tuple[np.ndarray, dict[str, float], float, list[int], list[int], dict[str, Any]]:
    if precomputed_label_ref is None:
        label_abs = paths.resolve(ep.query["label_path"])
        if label_abs is None:
            raise ValueError("query label_path is required")
        label_ref = read_image(label_abs, as_label=True)
    else:
        label_ref = precomputed_label_ref
    eval_slices = list(precomputed_eval_slices) if precomputed_eval_slices is not None else _query_slices_for_volume(ep, label_ref, debug_cfg)
    if not eval_slices:
        raise EmptyEvaluationSlicesError(
            "Volume episode resolved no evaluation slices: "
            f"dataset={ep.dataset!r}, task={ep.task!r}, episode_id={ep.episode_id!r}, "
            f"case_id={ep.query.get('case_id')!r}, depth={int(label_ref.array.shape[0])}, "
            f"valid_slices={ep.query.get('valid_slices')!r}, slice_idx={ep.query.get('slice_idx')!r}"
        )
    prewarm_query_feature_cache_ms = 0.0
    if precomputed_features_by_slice is None:
        prewarm_query_feature_cache_ms = _prewarm_volume_query_feature_cache(
            model=model,
            ep=ep,
            paths=paths,
            transform=transform,
            device=device,
            eval_slices=eval_slices,
            encoder_fingerprint=encoder_fingerprint,
            encoder_fingerprint_payload=encoder_fingerprint_payload,
            stability_cfg=stability_cfg,
            query_feature_cache=query_feature_cache,
            input_channel_metadata=input_channel_metadata,
            query_batch_size=query_batch_size,
        )
    pred_volume = np.zeros_like(label_ref.array, dtype=np.uint8)
    latency_ms = prewarm_query_feature_cache_ms + float(precomputed_shared_query_ms or 0.0)
    cache_hits = 0
    cache_misses = 0
    cache_paths: list[str] = []
    feature_exports: list[dict[str, str]] = []
    simmap_exports: list[dict[str, Any]] = []
    stability_info: dict[str, Any] = {}

    for z in eval_slices:
        pred_2d, _, slice_latency_ms, _, slice_metadata = _run_episode(
            model,
            ep,
            paths,
            transform,
            device,
            encoder_fingerprint=encoder_fingerprint,
            encoder_fingerprint_payload=encoder_fingerprint_payload,
            cache_context=cache_context,
            query_slice_idx=z,
            stability_cfg=stability_cfg,
            metric_names=metric_names,
            feature_export_root=feature_export_root,
            simmap_export_root=simmap_export_root,
            save_foreground=save_foreground,
            save_background=save_background,
            query_feature_cache=query_feature_cache,
            input_channel_metadata=input_channel_metadata,
            precomputed_query=(precomputed_features_by_slice or {}).get(int(z)) if precomputed_features_by_slice is not None else None,
        )
        _assign_volume_slice(pred_volume, z, pred_2d)
        latency_ms += slice_latency_ms
        cache_hits += int(slice_metadata.get("prototype_cache_hits", 0))
        cache_misses += int(slice_metadata.get("prototype_cache_misses", 0))
        cache_paths.extend(slice_metadata.get("prototype_cache_paths", []))
        if slice_metadata.get("feature_exports"):
            feature_exports.append(dict(slice_metadata.get("feature_exports", {})))
        if slice_metadata.get("simmap_exports"):
            simmap_exports.append(dict(slice_metadata.get("simmap_exports", {})))
        if not stability_info:
            stability_info = {
                "stability_setting": slice_metadata.get("stability_setting"),
                "query_transform": slice_metadata.get("query_transform"),
                "support_transform": slice_metadata.get("support_transform"),
            }

    gt_volume = apply_label_rule(label_ref.array, ep.query.get("mask_rule", ep.target_label_rule))
    pred_eval_volume = _mask_volume_to_eval_slices(pred_volume, eval_slices)
    gt_eval_volume = _mask_volume_to_eval_slices(gt_volume, eval_slices)
    spacing_3d = tuple(float(x) for x in (label_ref.spacing or (1.0, 1.0, 1.0))[: gt_eval_volume.ndim])
    metric_warnings: list[str] = []
    if not label_ref.spacing or len(label_ref.spacing) < gt_eval_volume.ndim:
        spacing_3d = tuple(1.0 for _ in range(gt_eval_volume.ndim))
        metric_warnings.append("missing_or_partial_spacing_fallback_to_unit")
    metrics = calculate_seg_metrics(pred_eval_volume, gt_eval_volume, spacing=spacing_3d, metrics=metric_names)
    metadata = {
        "encoder_fingerprint": encoder_fingerprint,
        "prototype_cache_hits": cache_hits,
        "prototype_cache_misses": cache_misses,
        "prototype_cache_paths": sorted(set(cache_paths)),
        "feature_exports": feature_exports,
        "simmap_exports": simmap_exports,
        "query_feature_cache_mode": (
            "precomputed_memory"
            if precomputed_features_by_slice is not None
            else (
                "disabled"
                if query_feature_cache is not None and not query_feature_cache.enabled
                else (query_feature_cache.mode if query_feature_cache is not None else "disk")
            )
        ),
        "query_batch_size": int(query_batch_size),
        "prewarm_query_feature_cache_ms": round(float(prewarm_query_feature_cache_ms), 4),
        "precomputed_shared_query_ms": round(float(precomputed_shared_query_ms or 0.0), 4),
        "precomputed_query_slices": len(precomputed_features_by_slice or {}),
        "metric_backend": "pymic_style_scipy",
        "metric_spacing": list(spacing_3d),
        "metric_region": "full_size_masked_eval_slices",
        "metric_slices": [int(z) for z in eval_slices],
        "metric_warnings": metric_warnings,
        **stability_info,
    }
    if input_channel_metadata:
        metadata["input_channels"] = dict(input_channel_metadata)
    return pred_volume, metrics, latency_ms, eval_slices, eval_slices, metadata


def _hash_file(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _path_stat_fingerprint(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    st = path.stat()
    return f"{int(st.st_size)}:{int(st.st_mtime_ns)}"


def _json_sha(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _resolve_model_config_path(model_cfg_filename: str) -> Path | None:
    candidates = [
        Path("configs") / model_cfg_filename,
        Path("mics/configs") / model_cfg_filename,
    ]
    for path in candidates:
        resolved = path.resolve()
        if resolved.exists():
            return resolved
    return None


def _build_encoder_fingerprint(
    model,
    setup: dict[str, Any],
    runtime_cfg: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    fe = model.feature_extractor
    fe_cfg = fe.config
    model_cfg_filename = setup.get("model_cfg_filename", "models.yaml")
    model_cfg_path = _resolve_model_config_path(model_cfg_filename)
    checkpoint_dir = ModelRegistry.get_declared_checkpoint_path(str(setup.get("name")), model_cfg_filename)
    checkpoint_mtime = None
    if checkpoint_dir and checkpoint_dir.exists():
        checkpoint_mtime = int(checkpoint_dir.stat().st_mtime)
    letterbox_cfg = runtime_cfg.get("letterbox") if isinstance(runtime_cfg.get("letterbox"), dict) else {}
    intensity_spec = runtime_cfg.get("intensity_spec") if isinstance(runtime_cfg.get("intensity_spec"), dict) else {}
    payload = {
        "model_alias": str(setup.get("name")),
        "model_family": str(fe_cfg.family),
        "model_config_path": str(model_cfg_path) if model_cfg_path else None,
        "model_config_hash": _hash_file(model_cfg_path),
        "checkpoint_path": str(checkpoint_dir) if checkpoint_dir else None,
        "checkpoint_mtime": checkpoint_mtime,
        "selected_layer": fe_cfg.layer,
        "output_policy": "prototype_matching",
        "encoder_image_size": int(fe_cfg.image_size),
        "normalization_version": runtime_cfg.get("normalization", "minmax"),
        "intensity_rule_id": intensity_spec.get("id"),
        "intensity_mode": intensity_spec.get("mode"),
        "intensity_range": intensity_spec.get("range"),
        "letterbox_enabled": bool(letterbox_cfg.get("enabled", False)),
        "letterbox_target": letterbox_cfg.get("target"),
        "letterbox_align": letterbox_cfg.get("align"),
        "letterbox_pad_value": letterbox_cfg.get("pad_value"),
        "prototype_schema_version": "v1",
    }
    if fe_cfg.family == "medsam3":
        payload["medsam3_weights"] = fe.mics_provenance
    return _json_sha(payload)[:20], payload


def _prototype_cache_path(
    paths: ProjectPaths,
    encoder_fingerprint: str,
    dataset: str,
    task: str,
    key_payload: dict[str, Any],
) -> Path:
    key_hash = _json_sha(key_payload)[:24]
    return paths.runtime_cache / "prototypes" / encoder_fingerprint / dataset / task / f"{key_hash}.pt"


def _query_feature_cache_path(
    paths: ProjectPaths,
    encoder_fingerprint: str,
    dataset: str,
    task: str,
    key_payload: dict[str, Any],
) -> Path:
    key_hash = _json_sha(key_payload)[:24]
    return paths.runtime_cache / "query_features" / encoder_fingerprint / dataset / task / f"{key_hash}.pt"


def _stability_cfg_from_runtime(runtime_cfg: dict[str, Any]) -> dict[str, Any]:
    setting = str(runtime_cfg.get("stability_setting", "baseline"))
    query_transform = parse_tta_transform(runtime_cfg.get("query_transform", {"type": "identity"}))
    support_transform = parse_tta_transform(runtime_cfg.get("support_transform", {"type": "identity"}))
    return {
        "stability_setting": setting,
        "query_transform": query_transform,
        "support_transform": support_transform,
        "query_transform_meta": query_transform.metadata(),
        "support_transform_meta": support_transform.metadata(),
    }


def _resolve_letterbox_runtime_cfg(runtime_cfg: dict[str, Any], model) -> dict[str, Any]:
    resolved = dict(runtime_cfg or {})
    letterbox = resolved.get("letterbox")
    if not isinstance(letterbox, dict):
        return resolved
    letterbox_cfg = dict(letterbox)
    if not bool(letterbox_cfg.get("enabled", False)):
        resolved["letterbox"] = letterbox_cfg
        return resolved
    target_raw = letterbox_cfg.get("target", "auto")
    if isinstance(target_raw, str) and target_raw.strip().lower() == "auto":
        target = 0
        fe = getattr(model, "feature_extractor", None)
        fe_cfg = getattr(fe, "config", None)
        image_size = getattr(fe_cfg, "image_size", None)
        if image_size not in (None, ""):
            target = int(image_size)
        family = str(getattr(fe_cfg, "family", "")).strip().lower() if fe_cfg is not None else ""
        if target <= 0 and family == "sam3":
            target = 1008
        if target <= 0:
            raise ValueError(f"letterbox.target='auto' cannot resolve image_size for model={type(model).__name__}")
        letterbox_cfg["target"] = int(target)
    else:
        letterbox_cfg["target"] = int(target_raw)
    letterbox_cfg.setdefault("pad_value", "min")
    letterbox_cfg.setdefault("align", "center")
    resolved["letterbox"] = letterbox_cfg
    return resolved


def _load_runtime_and_stability(paths: ProjectPaths, protocol: dict[str, Any], experiment: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    runtime_ref = experiment.get("runtime_transform")
    runtime_cfg = {}
    if isinstance(runtime_ref, dict):
        runtime_cfg = runtime_ref.get("runtime_transform", runtime_ref)
    elif runtime_ref:
        runtime_path = resolve_config_path(runtime_ref, paths.repo_root or paths.config_root)
        if runtime_path and runtime_path.exists():
            runtime_cfg = load_yaml(runtime_path).get("runtime_transform", {})
    runtime_cfg.setdefault("tensor_only", True)
    runtime_cfg.pop("resize", None)
    return runtime_cfg, _stability_cfg_from_runtime(runtime_cfg)


def _visualization_cfg(experiment: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    raw_cfg = experiment.get("visualization")
    if not isinstance(raw_cfg, dict):
        return {}
    default_cfg = raw_cfg.get("default")
    if isinstance(default_cfg, dict):
        vis_cfg = dict(default_cfg)
    else:
        vis_cfg = {
            key: value
            for key, value in raw_cfg.items()
            if key not in {"default", "datasets"} and not isinstance(value, dict)
        }
    task_key = f"{protocol.get('dataset')}_{protocol.get('task')}"
    dataset_overrides = raw_cfg.get("datasets")
    if isinstance(dataset_overrides, dict) and isinstance(dataset_overrides.get(task_key), dict):
        vis_cfg.update(dataset_overrides[task_key])
    return vis_cfg


def _load_split(paths: ProjectPaths, cfg, dataset: str, seed: int) -> dict[str, Any] | None:
    split_path = cfg.splits_dir / dataset / f"seed_{seed}.json"
    if not split_path.exists():
        return None
    return json.loads(split_path.read_text(encoding="utf-8"))


def _selection_cfg(protocol: dict[str, Any], key: str) -> dict[str, Any]:
    value = protocol.get(key)
    return value if isinstance(value, dict) else {}


def _patient_pool_from_split(split: dict[str, Any] | None, role: str) -> set[str]:
    if not split:
        return set()
    if role == "support":
        return {str(pid) for pid in split.get("support_pool_patients", [])}
    if role == "query":
        return {str(pid) for pid in split.get("query_pool_patients", [])}
    return set()


def _build_episodes_for_protocol(
    records: list[dict[str, Any]],
    protocol: dict[str, Any],
    *,
    num_shots: int,
    seed: int,
    split: dict[str, Any] | None,
    max_folds: int | None = None,
    dimension: str = "2D",
    max_support_slices_per_patient: int | None = None,
    support_pool_size: int | None = None,
    support_pool_n: int | None = None,
    support_folds: int | None = None,
    num_support_folds: int | None = None,
    query_exclusion_scope: str = "nested_support_pool",
    shot: int | None = None,
    query_num: int | None = None,
    query_sort_policy: str = "pid_lex",
    support_subset_policy: str = "center",
    support_mode: str = "patient_shot",
) -> list[Episode]:
    task = protocol["task"]
    query_cfg = _selection_cfg(protocol, "query_selection")
    support_cfg = _selection_cfg(protocol, "support_selection")
    query_role = str(query_cfg.get("split_role", "query"))
    support_role = str(support_cfg.get("split_role", "support"))
    query_exclude_flags = {str(flag) for flag in (query_cfg.get("exclude_quality_flags") or [])}
    support_exclude_flags = {str(flag) for flag in (support_cfg.get("exclude_quality_flags") or [])}
    query_split_pool = _patient_pool_from_split(split, query_role)
    support_split_pool = _patient_pool_from_split(split, support_role)

    filtered: list[dict[str, Any]] = []
    support_candidates: set[str] = set()
    query_candidates: set[str] = set()
    for rec in records:
        if task not in rec.get("tasks", {}):
            continue
        task_rec = rec["tasks"][task]
        if task_rec.get("exclude_from_eval"):
            continue
        patient_id = str(rec.get("patient_id") or rec.get("original_case_id"))
        quality_flags = {str(flag) for flag in (task_rec.get("quality_flags") or [])}
        support_allowed = not bool(quality_flags & support_exclude_flags)
        query_allowed = not bool(quality_flags & query_exclude_flags)
        if support_split_pool and patient_id not in support_split_pool:
            support_allowed = False
        if query_split_pool and patient_id not in query_split_pool:
            query_allowed = False
        if support_allowed:
            support_candidates.add(patient_id)
        if query_allowed:
            query_candidates.add(patient_id)
        if support_allowed or query_allowed:
            filtered.append(rec)

    support_pool_ids = sorted(support_candidates) if support_candidates else None
    query_pool_ids = sorted(query_candidates) if query_candidates else None
    if support_split_pool and support_pool_ids is None:
        raise ValueError(f"empty support pool after filters for dataset={protocol['dataset']} task={task}")
    if query_split_pool and query_pool_ids is None:
        raise ValueError(f"empty query pool after filters for dataset={protocol['dataset']} task={task}")
    episodes = build_auto_episodes(
        filtered,
        num_shots=num_shots,
        max_folds=max_folds,
        dimension=dimension,
        max_support_slices_per_patient=max_support_slices_per_patient,
        seed=seed,
        support_pool_size=support_pool_size,
        support_pool_n=support_pool_n,
        support_folds=support_folds,
        num_support_folds=num_support_folds,
        query_exclusion_scope=query_exclusion_scope,
        shot=shot,
        query_num=query_num,
        query_sort_policy=query_sort_policy,
        support_subset_policy=support_subset_policy,
        support_mode=support_mode,
        support_pool_patient_ids=support_pool_ids,
        query_pool_patient_ids=query_pool_ids,
    )
    return [ep for ep in episodes if ep.task == task]


def _resolve_manifest_path(
    paths: ProjectPaths,
    protocol: dict[str, Any],
    schema_modality: str | None = None,
) -> Path:
    manifest_rel = protocol["manifest"]
    manifest_path = paths.resolve(manifest_rel)
    if manifest_path is not None and manifest_path.exists():
        return manifest_path
    dataset = protocol["dataset"]
    modality = schema_modality or protocol.get("modality", "")
    candidates = [
        paths.manifests / "frame_validation" / f"{modality}__{dataset}_2sample.jsonl",
        paths.manifests / "frame_validation" / f"{dataset}_2sample.jsonl",
        paths.manifests / f"{dataset}.jsonl",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"manifest not found for dataset={dataset}: {manifest_rel}")


def _apply_debug_limits(episodes: list[Episode], debug_cfg: dict[str, Any] | None) -> list[Episode]:
    if not debug_cfg or not debug_cfg.get("enabled"):
        return episodes
    max_patients = int(debug_cfg.get("max_query_patients_per_task", 0) or 0)
    max_slices = int(debug_cfg.get("max_query_slices_per_patient", 0) or 0)
    if max_patients <= 0 and max_slices <= 0:
        return episodes

    grouped: dict[str, list[Episode]] = {}
    for ep in episodes:
        patient_id = str(ep.query.get("patient_id") or ep.query.get("case_id"))
        grouped.setdefault(patient_id, []).append(ep)

    selected: list[Episode] = []
    for patient_id in sorted(grouped):
        patient_eps = grouped[patient_id]
        if max_slices > 0:
            patient_eps = patient_eps[:max_slices]
        selected.extend(patient_eps)
        if max_patients > 0 and len({str(e.query.get("patient_id") or e.query.get("case_id")) for e in selected}) >= max_patients:
            break
    return selected


def _expand_legacy_experiment(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    if cfg_dict.get("datasets"):
        return cfg_dict
    return cfg_dict


def _model_setups(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    base = dict(cfg.get("model") or {})
    names = cfg.get("models") or ([base.get("name")] if base.get("name") else ["medsam"])
    setups = []
    for name in names:
        item = dict(base)
        item["name"] = name
        setups.append(item)
    return setups


def _prediction_output_root(cfg: dict[str, Any], experiment_name: str, stability_setting: str | None = None) -> str:
    root = (cfg.get("prediction_output") or {}).get("root")
    base_root = str(root) if root else f"predictions/{experiment_name}"
    if stability_setting:
        return str(Path(base_root) / "stability" / str(stability_setting))
    return base_root


def _episode_output_dir(cfg: dict[str, Any], paths: ProjectPaths, experiment_name: str) -> Path:
    episode_cfg = cfg.get("episode_generation") or {}
    save_dir = episode_cfg.get("save_dir")
    resolved = resolve_path(save_dir, paths.base_dir) if save_dir else None
    if resolved is not None:
        return resolved
    return paths.episodes / experiment_name


def _audit_csv_path(cfg: dict[str, Any], paths: ProjectPaths) -> Path:
    reports_root_cfg = (cfg.get("reports") or {}).get("root")
    reports_root = paths.resolve(reports_root_cfg) if reports_root_cfg else paths.reports
    if reports_root is None:
        reports_root = paths.reports
    return reports_root / "support_query_folds.csv"


def _feature_export_root(cfg: dict[str, Any], paths: ProjectPaths) -> Path:
    reports_root_cfg = (cfg.get("reports") or {}).get("root")
    reports_root = paths.resolve(reports_root_cfg) if reports_root_cfg else paths.reports
    if reports_root is None:
        reports_root = paths.reports
    return reports_root / "vis_features"


def _simmap_export_root(cfg: dict[str, Any], paths: ProjectPaths) -> Path:
    reports_root_cfg = (cfg.get("reports") or {}).get("root")
    reports_root = paths.resolve(reports_root_cfg) if reports_root_cfg else paths.reports
    if reports_root is None:
        reports_root = paths.reports
    return reports_root / "vis_simmaps"




def _resolve_experiment_runtime_cfg(path_cfg, cfg: dict[str, Any]) -> dict[str, Any]:
    runtime_ref = cfg.get("runtime_transform")
    if isinstance(runtime_ref, dict):
        runtime_cfg = runtime_ref.get("runtime_transform", runtime_ref)
    elif runtime_ref:
        runtime_path = resolve_config_path(runtime_ref, path_cfg.repo_root)
        runtime_cfg = load_yaml(runtime_path).get("runtime_transform", {}) if runtime_path and runtime_path.exists() else {}
    else:
        runtime_cfg = {}
    runtime_cfg.setdefault("tensor_only", True)
    runtime_cfg.pop("resize", None)
    return runtime_cfg


def _mean_metric_from_csv(csv_path: Path, metric_name: str) -> float | None:
    if not csv_path.exists():
        return None
    vals: list[float] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = row.get(metric_name)
            if raw in (None, ""):
                continue
            try:
                vals.append(float(raw))
            except ValueError:
                continue
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _build_stability_report(reports_root: Path, experiment_name: str) -> None:
    qc_dir = reports_root / "prediction_qc"
    baseline = _mean_metric_from_csv(qc_dir / f"{experiment_name}_baseline_metrics.csv", "dice")
    q_scale_vals = [
        _mean_metric_from_csv(qc_dir / f"{experiment_name}_q_scale_0.9_metrics.csv", "dice"),
        _mean_metric_from_csv(qc_dir / f"{experiment_name}_q_scale_1.1_metrics.csv", "dice"),
    ]
    s_scale_vals = [
        _mean_metric_from_csv(qc_dir / f"{experiment_name}_s_scale_0.9_metrics.csv", "dice"),
        _mean_metric_from_csv(qc_dir / f"{experiment_name}_s_scale_1.1_metrics.csv", "dice"),
    ]
    q_shift = _mean_metric_from_csv(qc_dir / f"{experiment_name}_q_shift_metrics.csv", "dice")
    s_shift = _mean_metric_from_csv(qc_dir / f"{experiment_name}_s_shift_metrics.csv", "dice")

    def _mean_or_none(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        if not present:
            return None
        return float(sum(present) / len(present))

    def _delta(target: float | None) -> str:
        if baseline is None or target is None:
            return ""
        return str(target - baseline)

    out_path = reports_root / "prediction_qc" / "stability_report.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "base_dsc",
                "q_scale_delta_dsc",
                "s_scale_delta_dsc",
                "q_shift_delta_dsc",
                "s_shift_delta_dsc",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "base_dsc": "" if baseline is None else str(baseline),
                "q_scale_delta_dsc": _delta(_mean_or_none(q_scale_vals)),
                "s_scale_delta_dsc": _delta(_mean_or_none(s_scale_vals)),
                "q_shift_delta_dsc": _delta(q_shift),
                "s_shift_delta_dsc": _delta(s_shift),
            }
        )


def _write_fold_audit_rows(
    *,
    cfg: dict[str, Any],
    paths: ProjectPaths,
    setup: dict[str, Any],
    protocol: dict[str, Any],
    seed: int,
    num_shots: int,
    episodes: list[Episode],
) -> None:
    if not episodes:
        return
    rows_by_fold: dict[int, list[Episode]] = {}
    for ep in episodes:
        fold = int((ep.metadata or {}).get("fold", 0))
        rows_by_fold.setdefault(fold, []).append(ep)
    audit_path = _audit_csv_path(cfg, paths)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "dataset",
        "task",
        "shot",
        "seed",
        "fold",
        "support_pool_size",
        "support_pool_patient_ids_json",
        "support_patient_ids_json",
        "query_patient_ids_json",
        "query_pool_size_full",
        "query_num_requested",
        "query_num_effective",
        "query_num_truncated",
        "query_sort_policy",
        "support_exclusion_patient_ids_json",
        "support_count",
        "query_count",
        "episode_count",
        "support_subset_policy",
        "support_mode",
        "warnings_json",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    existing = ""
    if audit_path.exists():
        try:
            existing = audit_path.read_text(encoding="utf-8")
        except OSError:
            existing = ""
    if not existing:
        writer.writeheader()
    for fold, fold_eps in sorted(rows_by_fold.items()):
        meta = fold_eps[0].metadata or {}
        writer.writerow(
            {
                "model": setup.get("name"),
                "dataset": protocol["dataset"],
                "task": protocol["task"],
                "shot": num_shots,
                "seed": seed,
                "fold": fold,
                "support_pool_size": meta.get("support_pool_size"),
                "support_pool_patient_ids_json": json.dumps(meta.get("support_pool_patient_ids", [])),
                "support_patient_ids_json": json.dumps(meta.get("support_patient_ids", [])),
                "query_patient_ids_json": json.dumps(meta.get("query_patient_ids", [])),
                "query_pool_size_full": meta.get("query_pool_size_full"),
                "query_num_requested": meta.get("query_num_requested"),
                "query_num_effective": meta.get("query_num_effective"),
                "query_num_truncated": bool(meta.get("query_num_truncated", False)),
                "query_sort_policy": meta.get("query_sort_policy", "pid_lex"),
                "support_exclusion_patient_ids_json": json.dumps(meta.get("query_exclusion_patient_ids", [])),
                "support_count": len(meta.get("support_patient_ids", [])),
                "query_count": len(meta.get("query_patient_ids", [])),
                "episode_count": len(fold_eps),
                "support_subset_policy": meta.get("support_subset_policy", "center"),
                "support_mode": meta.get("support_mode", "patient_shot"),
                "warnings_json": json.dumps(meta.get("warnings", [])),
            }
        )
    # s3mount returns EPERM on O_APPEND. Rewrite, and keep going if the audit file cannot be replaced.
    try:
        if audit_path.exists():
            try:
                audit_path.unlink()
            except OSError:
                pass
        audit_path.write_text(existing + buf.getvalue(), encoding="utf-8")
    except OSError:
        return


def _fold_output_subdir(episode: Episode) -> str:
    meta = episode.metadata or {}
    fold = int(meta.get("fold", 0))
    seed = int(meta.get("seed", 0))
    return f"{episode.dataset}_{episode.task}_seed{seed}_fold{fold}"


def _prediction_save_limit(cfg: dict[str, Any]) -> int | None:
    prediction_cfg = cfg.get("prediction_output") if isinstance(cfg.get("prediction_output"), dict) else {}
    raw = prediction_cfg.get("save_mask_num_per_fold")
    if raw in (None, ""):
        return None
    limit = int(raw)
    if limit < 0:
        raise ValueError("prediction_output.save_mask_num_per_fold must be >= 0 or null")
    return limit


def _prediction_save_key(episode: Episode, setup: dict[str, Any], stability_setting: str) -> tuple[str, str, str, int, int, str]:
    meta = episode.metadata or {}
    return (
        str(setup.get("name")),
        str(episode.dataset),
        str(episode.task),
        int(meta.get("seed", 0)),
        int(meta.get("fold", 0)),
        str(stability_setting),
    )


def _should_save_prediction(
    *,
    save_limit: int | None,
    counters: dict[tuple[str, str, str, int, int, str], int],
    episode: Episode,
    setup: dict[str, Any],
    stability_setting: str,
) -> bool:
    if save_limit is None:
        return True
    key = _prediction_save_key(episode, setup, stability_setting)
    saved = int(counters.get(key, 0))
    if saved >= save_limit:
        return False
    counters[key] = saved + 1
    return True


def _fold_metrics_path(
    *,
    reports_root: Path,
    setup: dict[str, Any],
    episode: Episode,
) -> Path:
    return (
        reports_root
        / "prediction_qc"
        / "folds"
        / str(setup.get("name"))
        / f"{episode.dataset}_{episode.task}"
        / _fold_output_subdir(episode)
        / "metrics.csv"
    )


def _fold_prediction_manifest_path(writer: PredictionWriter, episode: Episode) -> Path:
    output_dir = writer.task_dir(episode.dataset, episode.task) / writer._sanitize_output_subdir(
        _fold_output_subdir(episode)
    )
    return output_dir / "prediction_manifest.jsonl"


def _resume_folds_enabled() -> bool:
    return os.environ.get("MICS_RESUME_FOLDS", "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _fold_metrics_data_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size <= 0:
        return 0
    try:
        with path.open("r", newline="", encoding="utf-8") as f:
            return sum(1 for row in csv.DictReader(f) if any((value or "").strip() for value in row.values()))
    except Exception:
        return 0


def _fold_metrics_complete(path: Path, expected_rows: int) -> bool:
    return expected_rows > 0 and path.exists() and _fold_metrics_data_rows(path) == expected_rows


def _copy_fold_metrics_to_summary(
    *,
    fold_metrics_path: Path,
    csv_writer: csv.DictWriter,
    fieldnames: list[str],
) -> None:
    with fold_metrics_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if any((value or "").strip() for value in row.values()):
                csv_writer.writerow({name: row.get(name, "") for name in fieldnames})


def _copy_fold_manifest_to_run_manifest(writer: PredictionWriter, episode: Episode) -> None:
    if writer.manifest_scope == "task":
        return
    fold_manifest = _fold_prediction_manifest_path(writer, episode)
    if not fold_manifest.exists() or fold_manifest.stat().st_size <= 0:
        return
    try:
        for line in fold_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                _append_jsonl(writer.manifest_path, line)
    except OSError:
        return


def _filter_resume_episodes(
    *,
    episodes: list[Episode],
    reports_root: Path,
    setup: dict[str, Any],
    writer: PredictionWriter,
    csv_writer: csv.DictWriter,
    csv_fieldnames: list[str],
) -> tuple[list[Episode], bool]:
    if not _resume_folds_enabled():
        return episodes, False

    grouped: OrderedDict[int, list[Episode]] = OrderedDict()
    for ep in episodes:
        fold = int((ep.metadata or {}).get("fold", 0))
        grouped.setdefault(fold, []).append(ep)

    selected: list[Episode] = []
    skipped_any = False
    for fold_eps in grouped.values():
        first_ep = fold_eps[0]
        metrics_path = _fold_metrics_path(reports_root=reports_root, setup=setup, episode=first_ep)
        if _fold_metrics_complete(metrics_path, len(fold_eps)):
            _copy_fold_metrics_to_summary(
                fold_metrics_path=metrics_path,
                csv_writer=csv_writer,
                fieldnames=csv_fieldnames,
            )
            _copy_fold_manifest_to_run_manifest(writer, first_ep)
            skipped_any = True
            continue

        try:
            metrics_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            _fold_prediction_manifest_path(writer, first_ep).unlink(missing_ok=True)
        except OSError:
            pass
        selected.extend(fold_eps)
    return selected, skipped_any


def _write_fold_metrics_row(
    *,
    reports_root: Path,
    setup: dict[str, Any],
    episode: Episode,
    fieldnames: list[str],
    row: dict[str, Any],
) -> None:
    fold_metrics_path = _fold_metrics_path(reports_root=reports_root, setup=setup, episode=episode)
    fold_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    # s3mount returns EPERM on O_APPEND. Rewrite the small fold CSV instead.
    existing = fold_metrics_path.read_text(encoding="utf-8") if fold_metrics_path.exists() else ""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    if not existing:
        writer.writeheader()
    writer.writerow({name: row.get(name, "") for name in fieldnames})
    fold_metrics_path.write_text(existing + buf.getvalue(), encoding="utf-8")


def _run_dataset_protocols(
    *,
    cfg: dict[str, Any],
    paths: ProjectPaths,
    path_cfg,
    experiment_name: str,
    setup: dict[str, Any],
    writer: PredictionWriter,
    csv_writer: csv.DictWriter,
    csv_fieldnames: list[str],
    metric_names: list[str],
    dataset_protocols: list[dict[str, Any]],
    resolved_paths: dict[str, Any],
    reports_root: Path,
) -> None:
    if setup["name"] in ("sam3_concept_text", "medsam3_concept_text"):
        from mics.task_heads.sam3_concept_protocol import episode_runner, run_dataset_protocols

        return run_dataset_protocols(
            run_episode=episode_runner(setup["name"]),
            cfg=cfg, paths=paths, path_cfg=path_cfg,
            experiment_name=experiment_name, setup=setup, writer=writer,
            csv_writer=csv_writer, csv_fieldnames=csv_fieldnames,
            metric_names=metric_names, dataset_protocols=dataset_protocols,
            resolved_paths=resolved_paths, reports_root=reports_root,
        )

    shots = cfg.get("shots", [1])
    seeds = cfg.get("seeds", [0])
    debug_cfg = cfg.get("debug") or {}
    max_tasks = int(debug_cfg.get("max_tasks", 0) or 0)
    device = torch.device(str(setup.get("device", "cuda")))
    model: Any | None = None

    def ensure_model_loaded() -> Any:
        nonlocal model
        if model is None:
            model = _load_model(setup, setup.get("model_cfg_filename"))
            model.to(device)
            model.eval()
        return model

    episode_dir = _episode_output_dir(cfg, paths, experiment_name)
    episode_dir.mkdir(parents=True, exist_ok=True)
    save_limit = _prediction_save_limit(cfg)
    save_counters: dict[tuple[str, str, str, int, int, str], int] = {}

    tasks_done = 0
    for dataset_entry in cfg.get("datasets", []):
        if max_tasks > 0 and tasks_done >= max_tasks:
            break
        protocol_path = resolve_config_path(dataset_entry["config"], path_cfg.repo_root)
        if protocol_path is None or not protocol_path.exists():
            raise FileNotFoundError(f"dataset protocol not found: {dataset_entry['config']}")
        protocol = load_yaml(protocol_path)
        schema_path = resolve_config_path(protocol["schema"], path_cfg.repo_root)
        schema = load_schema(schema_path, base_dir=paths.base_dir, repo_root=path_cfg.repo_root, mics_cfg=path_cfg)
        input_channel_metadata = resolve_input_channel_metadata(protocol, schema)
        manifest_path = _resolve_manifest_path(paths, protocol, schema_modality=schema.modality)
        records = ManifestStore(manifest_path).read()
        if protocol not in dataset_protocols:
            dataset_protocols.append(protocol)
            resolved_paths[str(protocol_path)] = _hash_file(protocol_path)
            resolved_paths[str(schema_path)] = _hash_file(schema_path)
            resolved_paths[str(manifest_path)] = _path_stat_fingerprint(manifest_path)

        task_ran = False
        query_feature_cache: QueryFeatureCache | None = None
        query_cache_task_dir: Path | None = None
        for seed in seeds:
            split = _load_split(paths, path_cfg, protocol["dataset"], seed)
            if debug_cfg.get("enabled") and debug_cfg.get("ignore_split"):
                split = None
            max_folds = cfg.get("max_folds")
            if max_folds is None:
                max_folds = setup.get("max_folds")
            if debug_cfg.get("enabled"):
                debug_max_folds = debug_cfg.get("max_folds")
                if debug_max_folds not in (None, "", 0):
                    max_folds = int(debug_max_folds)
            if max_folds not in (None, ""):
                max_folds = int(max_folds)
            max_support_slices = debug_cfg.get("max_support_slices_per_patient")
            max_support_slices_int = int(max_support_slices) if max_support_slices not in (None, "") else None
            for num_shots in shots:
                effective_shot = int(num_shots)
                support_pool_size = (
                    cfg.get("support_pool_size")
                    or cfg.get("n")
                    or effective_shot
                )
                support_pool_n = cfg.get("support_pool_n")
                support_folds = cfg.get("support_folds")
                num_support_folds = cfg.get("num_support_folds")
                query_exclusion_scope = str(cfg.get("query_exclusion_scope", "nested_support_pool"))
                query_num = cfg.get("query_num")
                query_sort_policy = str(cfg.get("query_sort_policy", "pid_lex"))
                support_subset_policy = str(cfg.get("support_subset_policy", "center"))
                support_mode = str(cfg.get("support_mode", "patient_shot"))
                episode_build_context = {
                    "protocol_path": str(protocol_path),
                    "schema_path": str(schema_path),
                    "manifest_path": str(manifest_path),
                    "protocol_hash": resolved_paths.get(str(protocol_path)),
                    "schema_hash": resolved_paths.get(str(schema_path)),
                    "manifest_fingerprint": resolved_paths.get(str(manifest_path)),
                    "input_channel_metadata": input_channel_metadata,
                }
                try:
                    episodes = _build_episodes_for_protocol(
                        records,
                        protocol,
                        num_shots=effective_shot,
                        seed=seed,
                        split=split,
                        max_folds=max_folds,
                        dimension=schema.dimension,
                        max_support_slices_per_patient=max_support_slices_int,
                        support_pool_size=int(support_pool_size),
                        support_pool_n=int(support_pool_n) if support_pool_n is not None else None,
                        support_folds=int(support_folds) if support_folds is not None else None,
                        num_support_folds=int(num_support_folds) if num_support_folds is not None else None,
                        query_exclusion_scope=query_exclusion_scope,
                        shot=effective_shot,
                        query_num=query_num,
                        query_sort_policy=query_sort_policy,
                        support_subset_policy=support_subset_policy,
                        support_mode=support_mode,
                    )
                except ValueError as exc:
                    csv_writer.writerow(
                        {
                            "model": setup.get("name"),
                            "episode_id": "",
                            "dataset": protocol["dataset"],
                            "task": protocol["task"],
                            "case_id": "",
                            **_empty_metric_row(metric_names),
                            "latency_ms": "",
                            "prediction_path": f"EPISODE_BUILD_ERROR: {type(exc).__name__}: {exc}",
                            "predicted_slices": "",
                            "eval_slices": "",
                            "metric_slices": "",
                        }
                    )
                    continue
                episodes = _apply_debug_limits(episodes, debug_cfg)
                if not episodes:
                    continue
                episode_path = (
                    episode_dir / f"{protocol['dataset']}_{protocol['task']}_{effective_shot}shot_seed{seed}.jsonl"
                )
                try:
                    EpisodeStore(episode_path).write(episodes)
                    resolved_paths[str(episode_path)] = _hash_file(episode_path)
                except OSError:
                    pass
                _write_fold_audit_rows(
                    cfg=cfg,
                    paths=paths,
                    setup=setup,
                    protocol=protocol,
                    seed=int(seed),
                    num_shots=effective_shot,
                    episodes=episodes,
                )
                episodes, skipped_complete_folds = _filter_resume_episodes(
                    episodes=episodes,
                    reports_root=reports_root,
                    setup=setup,
                    writer=writer,
                    csv_writer=csv_writer,
                    csv_fieldnames=csv_fieldnames,
                )
                if skipped_complete_folds:
                    task_ran = True

                if not episodes:
                    continue

                model_for_run = ensure_model_loaded()
                runtime_cfg, stability_cfg = _load_runtime_and_stability(paths, protocol, cfg)
                runtime_cfg = _resolve_letterbox_runtime_cfg(runtime_cfg, model_for_run)
                intensity_rules = _load_intensity_preprocess_rules(paths, runtime_cfg)
                runtime_cfg["intensity_spec"] = _resolve_intensity_spec_for_dataset(
                    dataset_name=str(schema.dataset_name),
                    modality=str(schema.modality),
                    runtime_cfg=runtime_cfg,
                    rules=intensity_rules,
                )
                stability_cfg = _stability_cfg_from_runtime(runtime_cfg)
                transform = RuntimeTransform(runtime_cfg)
                vis_cfg = _visualization_cfg(cfg, protocol)
                vis_feat = bool(vis_cfg.get("vis_feat", False))
                vis_simmap = bool(vis_cfg.get("vis_simmap", False))
                save_foreground = bool(vis_cfg.get("save_foreground", False))
                save_background = bool(vis_cfg.get("save_background", False))
                feature_export_root = _feature_export_root(cfg, paths) if vis_feat else None
                simmap_export_root = _simmap_export_root(cfg, paths) if vis_simmap else None
                encoder_fingerprint, encoder_fingerprint_payload = _build_encoder_fingerprint(
                    model_for_run, setup, runtime_cfg
                )
                query_cache_cfg = _query_feature_cache_cfg(runtime_cfg, cfg)
                query_feature_cache = QueryFeatureCache(
                    enabled=bool(query_cache_cfg.get("enabled", True)),
                    mode=str(query_cache_cfg.get("mode", "memory_lru")),
                    max_entries=int(query_cache_cfg.get("max_entries", 16) or 16),
                    disk_dtype=str(query_cache_cfg.get("disk_dtype", "float16")),
                    max_gb=query_cache_cfg.get("max_gb"),
                    cleanup_after_task=bool(query_cache_cfg.get("cleanup_after_task", True)),
                )
                query_cache_task_dir = _query_feature_cache_task_dir(
                    paths, encoder_fingerprint, str(protocol["dataset"]), str(protocol["task"])
                )
                query_batch_size = _query_batch_size_cfg(runtime_cfg, cfg)

                for episode_group in _group_episodes_by_query(episodes, input_channel_metadata):
                    first_group_ep = episode_group[0]
                    group_label_ref = None
                    group_eval_slices = None
                    group_precomputed_features = None
                    group_precomputed_query = None
                    group_precomputed_encode_ms = 0.0
                    group_is_volume = False
                    try:
                        group_label_abs = paths.resolve(first_group_ep.query["label_path"])
                        if group_label_abs is None:
                            raise ValueError("query label_path is required")
                        group_label_ref = read_image(group_label_abs, as_label=True)
                        group_is_volume = _is_volume_label(group_label_ref)
                        if group_is_volume:
                            group_eval_slices = _query_slices_for_volume(first_group_ep, group_label_ref, debug_cfg)
                            group_encode_start = _now_ms()
                            group_precomputed_features = _encode_volume_query_features_once(
                                model=model_for_run,
                                ep=first_group_ep,
                                paths=paths,
                                transform=transform,
                                device=device,
                                label_ref=group_label_ref,
                                eval_slices=group_eval_slices,
                                stability_cfg=stability_cfg,
                                input_channel_metadata=input_channel_metadata,
                                query_batch_size=query_batch_size,
                            )
                            group_precomputed_encode_ms = _now_ms() - group_encode_start
                        else:
                            group_encode_start = _now_ms()
                            group_precomputed_query = _encode_query_feature_once(
                                model=model_for_run,
                                ep=first_group_ep,
                                paths=paths,
                                transform=transform,
                                device=device,
                                label_ref=group_label_ref,
                                stability_cfg=stability_cfg,
                                input_channel_metadata=input_channel_metadata,
                            )
                            group_precomputed_encode_ms = _now_ms() - group_encode_start
                    except Exception:
                        group_label_ref = None
                        group_eval_slices = None
                        group_precomputed_features = None
                        group_precomputed_query = None
                        group_precomputed_encode_ms = 0.0
                        group_is_volume = False
                    for group_ep_idx, ep in enumerate(episode_group):
                        try:
                            if group_label_ref is not None:
                                label_ref = group_label_ref
                            else:
                                label_abs = paths.resolve(ep.query["label_path"])
                                if label_abs is None:
                                    raise ValueError("query label_path is required")
                                label_ref = read_image(label_abs, as_label=True)
                            if group_is_volume or _is_volume_label(label_ref):
                                pred, metrics, latency_ms, predicted_slices, eval_slices, inference_metadata = _run_volume_episode(
                                    model_for_run,
                                    ep,
                                    paths,
                                    transform,
                                    device,
                                    debug_cfg,
                                    encoder_fingerprint=encoder_fingerprint,
                                    encoder_fingerprint_payload=encoder_fingerprint_payload,
                                    cache_context=episode_build_context,
                                    stability_cfg=stability_cfg,
                                    metric_names=metric_names,
                                    feature_export_root=feature_export_root,
                                    simmap_export_root=simmap_export_root,
                                    save_foreground=save_foreground,
                                    save_background=save_background,
                                    query_feature_cache=query_feature_cache,
                                    input_channel_metadata=input_channel_metadata,
                                    query_batch_size=query_batch_size,
                                    precomputed_features_by_slice=group_precomputed_features,
                                    precomputed_label_ref=group_label_ref,
                                    precomputed_eval_slices=group_eval_slices,
                                    precomputed_shared_query_ms=group_precomputed_encode_ms if group_ep_idx == 0 else 0.0,
                                )
                                slice_idx = None
                            else:
                                pred, metrics, latency_ms, _, inference_metadata = _run_episode(
                                    model_for_run,
                                    ep,
                                    paths,
                                    transform,
                                    device,
                                    encoder_fingerprint=encoder_fingerprint,
                                    encoder_fingerprint_payload=encoder_fingerprint_payload,
                                    cache_context=episode_build_context,
                                    stability_cfg=stability_cfg,
                                    metric_names=metric_names,
                                    feature_export_root=feature_export_root,
                                    simmap_export_root=simmap_export_root,
                                    save_foreground=save_foreground,
                                    save_background=save_background,
                                    query_feature_cache=query_feature_cache,
                                    input_channel_metadata=input_channel_metadata,
                                    precomputed_query=group_precomputed_query,
                                    precomputed_shared_query_ms=group_precomputed_encode_ms if group_ep_idx == 0 else 0.0,
                                )
                                slice_idx = ep.query.get("slice_idx")
                                eval_slices = ep.query.get("valid_slices", [])
                                predicted_slices = [int(slice_idx)] if slice_idx is not None else []
                        except Exception as exc:
                            if isinstance(exc, EmptyEvaluationSlicesError):
                                raise
                            error_row = {
                                "model": setup.get("name"),
                                "episode_id": ep.episode_id,
                                "dataset": ep.dataset,
                                "task": ep.task,
                                "case_id": ep.query.get("case_id"),
                                **_empty_metric_row(metric_names),
                                "latency_ms": "",
                                "prediction_path": f"ERROR: {type(exc).__name__}: {exc}",
                                "predicted_slices": "",
                                "eval_slices": "",
                                "metric_slices": "",
                            }
                            csv_writer.writerow(error_row)
                            _write_fold_metrics_row(
                                reports_root=reports_root,
                                setup=setup,
                                episode=ep,
                                fieldnames=csv_fieldnames,
                                row=error_row,
                            )
                            continue
                        stability_setting = str(stability_cfg.get("stability_setting", "baseline"))
                        save_prediction = _should_save_prediction(
                            save_limit=save_limit,
                            counters=save_counters,
                            episode=ep,
                            setup=setup,
                            stability_setting=stability_setting,
                        )
                        pred_path_rel = "SKIPPED_NOT_SAVED"
                        if save_prediction:
                            pred_path = writer.save(
                                case_id=ep.query["case_id"],
                                dataset=ep.dataset,
                                task=ep.task,
                                prediction=pred,
                                canonical_label_path=ep.query["label_path"],
                                label_rule=ep.query.get("mask_rule", ep.target_label_rule),
                                runtime_transform=runtime_cfg,
                                tta={"enabled": False},
                                stability_setting=stability_setting,
                                query_transform=stability_cfg.get("query_transform_meta"),
                                support_transform=stability_cfg.get("support_transform_meta"),
                                eval_slices=eval_slices,
                                predicted_slices=predicted_slices,
                                slice_idx=slice_idx,
                                inference_metadata=inference_metadata,
                                output_subdir=_fold_output_subdir(ep),
                            )
                            pred_path_rel = str(pred_path.relative_to(paths.base_dir))
                        row = {
                            "model": setup.get("name"),
                            "episode_id": ep.episode_id,
                            "dataset": ep.dataset,
                            "task": ep.task,
                            "case_id": ep.query["case_id"],
                            "latency_ms": latency_ms,
                            "prediction_path": pred_path_rel,
                            "predicted_slices": json.dumps(predicted_slices),
                            "eval_slices": json.dumps(eval_slices),
                            "metric_slices": json.dumps(predicted_slices or eval_slices),
                        }
                        row.update({name: metrics.get(name, "") for name in metric_names})
                        csv_writer.writerow(row)
                        _write_fold_metrics_row(
                            reports_root=reports_root,
                            setup=setup,
                            episode=ep,
                            fieldnames=csv_fieldnames,
                            row=row,
                        )
                        task_ran = True
        if (
            query_feature_cache is not None
            and query_cache_task_dir is not None
            and query_feature_cache.enabled
            and query_feature_cache.mode == "disk"
            and query_feature_cache.cleanup_after_task
        ):
            shutil.rmtree(query_cache_task_dir, ignore_errors=True)
        if task_ran:
            tasks_done += 1

    if model is not None:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _write_resolved_config(
    writer: PredictionWriter,
    *,
    experiment: dict[str, Any],
    dataset_protocols: list[dict[str, Any]],
    resolved_paths: dict[str, Any],
) -> Path:
    payload = {
        "experiment": experiment,
        "dataset_protocols": dataset_protocols,
        "resolved_paths": resolved_paths,
    }
    out_path = writer.root / "resolved_config.yaml"
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_path


def _apply_experiment_overrides(cfg: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    if not overrides:
        return cfg
    out = dict(cfg)
    if overrides.get("models") is not None:
        out["models"] = list(overrides["models"])
    if overrides.get("shots") is not None:
        out["shots"] = [int(v) for v in overrides["shots"]]
    if overrides.get("seeds") is not None:
        out["seeds"] = [int(v) for v in overrides["seeds"]]
    if overrides.get("support_pool_size") is not None:
        out["support_pool_size"] = int(overrides["support_pool_size"])
    if "query_num" in overrides:
        out["query_num"] = overrides.get("query_num")
    if overrides.get("folds") is not None:
        out["max_folds"] = int(overrides["folds"])
    if overrides.get("tasks"):
        task_filters = {str(v) for v in overrides["tasks"]}
        datasets = []
        for entry in out.get("datasets", []):
            config_ref = str(entry.get("config", ""))
            key = Path(config_ref).stem
            if key in task_filters or config_ref in task_filters:
                datasets.append(entry)
        out["datasets"] = datasets
    return out


def run_experiment(
    experiment_path: str | Path,
    *,
    config_path: str | Path | None = None,
    override_base_dir: str | Path | None = None,
    experiment_overrides: dict[str, Any] | None = None,
) -> Path:
    path_cfg = load_mics_config(config_path)

    experiment_path = Path(experiment_path).expanduser().resolve()
    if not experiment_path.is_absolute() or not experiment_path.exists():
        candidate = path_cfg.repo_root / experiment_path
        if candidate.exists():
            experiment_path = candidate

    cfg = load_yaml(experiment_path, base_dir=override_base_dir or path_cfg.data_root)
    cfg = _apply_experiment_overrides(cfg, experiment_overrides)
    cfg = _expand_legacy_experiment(cfg)
    metric_names = _resolve_metric_names(cfg)
    runtime_cfg_for_output = _resolve_experiment_runtime_cfg(path_cfg, cfg)
    stability_cfg_for_output = _stability_cfg_from_runtime(runtime_cfg_for_output)
    stability_setting = str(stability_cfg_for_output.get("stability_setting", "baseline"))

    if cfg.get("datasets"):
        paths = ProjectPaths.from_mics_config(path_cfg)
        experiment_name = cfg["experiment_name"]
        prediction_root = _prediction_output_root(cfg, experiment_name, stability_setting=stability_setting)
        reports_root_cfg = (cfg.get("reports") or {}).get("root")
        reports_root = paths.resolve(reports_root_cfg) if reports_root_cfg else paths.reports
        if reports_root is None:
            reports_root = paths.reports
        results_csv = reports_root / "prediction_qc" / f"{experiment_name}_{stability_setting}_metrics.csv"
        results_csv.parent.mkdir(parents=True, exist_ok=True)
        try:
            if results_csv.exists():
                results_csv.unlink()
        except OSError:
            pass

        dataset_protocols: list[dict[str, Any]] = []
        resolved_paths: dict[str, Any] = {"experiment": str(experiment_path)}

        with results_csv.open("w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "model",
                "episode_id",
                "dataset",
                "task",
                "case_id",
                *metric_names,
                "latency_ms",
                "prediction_path",
                "predicted_slices",
                "eval_slices",
                "metric_slices",
            ]
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            csv_writer.writeheader()

            for setup in _model_setups(cfg):
                writer = PredictionWriter(
                    paths,
                    experiment_name,
                    output_root=prediction_root,
                    model_alias=str(setup.get("name")),
                )
                try:
                    if writer.manifest_path.exists():
                        writer.manifest_path.unlink()
                except OSError:
                    pass
                try:
                    _run_dataset_protocols(
                        cfg=cfg,
                        paths=paths,
                        path_cfg=path_cfg,
                        experiment_name=experiment_name,
                        setup=setup,
                        writer=writer,
                        csv_writer=csv_writer,
                        csv_fieldnames=fieldnames,
                        metric_names=metric_names,
                        dataset_protocols=dataset_protocols,
                        resolved_paths=resolved_paths,
                        reports_root=reports_root,
                    )
                    _write_resolved_config(
                        writer,
                        experiment=cfg,
                        dataset_protocols=dataset_protocols,
                        resolved_paths={**resolved_paths, "model": setup.get("name")},
                    )
                except Exception as exc:
                    csv_writer.writerow(
                        {
                            "model": setup.get("name"),
                            "episode_id": "",
                            "dataset": "",
                            "task": "",
                            "case_id": "",
                            **_empty_metric_row(metric_names),
                            "latency_ms": "",
                            "prediction_path": f"MODEL_ERROR: {type(exc).__name__}: {exc}",
                            "predicted_slices": "",
                            "eval_slices": "",
                            "metric_slices": "",
                        }
                    )

        _build_stability_report(reports_root, experiment_name)
        return results_csv

    if override_base_dir is None and cfg.get("base_dir") in (None, ".", ""):
        cfg["base_dir"] = str(path_cfg.data_root)
    paths = ProjectPaths.from_config(cfg, repo_root=path_cfg.repo_root, default_base=path_cfg.data_root)
    setup = cfg.get("setup", {})
    device = torch.device(setup.get("device", "cuda"))
    model = _load_model(setup, setup.get("model_cfg_filename"))
    model.to(device)
    model.eval()

    runtime_cfg = _resolve_experiment_runtime_cfg(path_cfg, cfg)
    runtime_cfg = _resolve_letterbox_runtime_cfg(runtime_cfg, model)
    intensity_rules = _load_intensity_preprocess_rules(paths, runtime_cfg)
    runtime_cfg["intensity_spec"] = _resolve_intensity_spec_for_dataset(
        dataset_name=str(cfg.get("dataset", "")),
        modality=str(cfg.get("modality", "")),
        runtime_cfg=runtime_cfg,
        rules=intensity_rules,
    )
    stability_cfg = _stability_cfg_from_runtime(runtime_cfg)
    transform = RuntimeTransform(runtime_cfg)
    vis_cfg = cfg.get("visualization") if isinstance(cfg.get("visualization"), dict) else {}
    feature_export_root = _feature_export_root(cfg, paths) if bool(vis_cfg.get("vis_feat", False)) else None
    simmap_export_root = _simmap_export_root(cfg, paths) if bool(vis_cfg.get("vis_simmap", False)) else None
    writer = PredictionWriter(paths, cfg["experiment_name"])

    if cfg.get("episodes"):
        episodes = list(EpisodeStore(paths.resolve(cfg["episodes"])).iter_episodes())
    else:
        records = ManifestStore(paths.resolve(cfg["manifest"])).read()
        episodes = build_auto_episodes(records, num_shots=int(setup.get("num_shots", 1)), max_folds=setup.get("max_folds"))

    results_csv = paths.reports / "prediction_qc" / f"{cfg['experiment_name']}_metrics.csv"
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    with results_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "episode_id",
            "dataset",
            "task",
            "case_id",
            *metric_names,
            "latency_ms",
            "prediction_path",
            "predicted_slices",
            "eval_slices",
            "metric_slices",
        ]
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        encoder_fingerprint, encoder_fingerprint_payload = _build_encoder_fingerprint(
            model, setup, runtime_cfg
        )
        query_cache_cfg = _query_feature_cache_cfg(runtime_cfg, cfg)
        query_feature_cache = QueryFeatureCache(
            enabled=bool(query_cache_cfg.get("enabled", True)),
            mode=str(query_cache_cfg.get("mode", "memory_lru")),
            max_entries=int(query_cache_cfg.get("max_entries", 16) or 16),
            disk_dtype=str(query_cache_cfg.get("disk_dtype", "float16")),
            max_gb=query_cache_cfg.get("max_gb"),
            cleanup_after_task=bool(query_cache_cfg.get("cleanup_after_task", True)),
        )
        query_cache_task_dirs: set[Path] = set()
        for ep in episodes:
            query_cache_task_dirs.add(
                _query_feature_cache_task_dir(paths, encoder_fingerprint, str(ep.dataset), str(ep.task))
            )
            pred, metrics, latency_ms, _, inference_metadata = _run_episode(
                model,
                ep,
                paths,
                transform,
                device,
                encoder_fingerprint=encoder_fingerprint,
                encoder_fingerprint_payload=encoder_fingerprint_payload,
                stability_cfg=stability_cfg,
                metric_names=metric_names,
                feature_export_root=feature_export_root,
                simmap_export_root=simmap_export_root,
                save_foreground=bool(vis_cfg.get("save_foreground", False)),
                save_background=bool(vis_cfg.get("save_background", False)),
                query_feature_cache=query_feature_cache,
            )
            slice_idx = ep.query.get("slice_idx")
            eval_slices = ep.query.get("valid_slices", [])
            predicted_slices = [int(slice_idx)] if slice_idx is not None else []
            pred_path = writer.save(
                case_id=ep.query["case_id"],
                dataset=ep.dataset,
                task=ep.task,
                prediction=pred,
                canonical_label_path=ep.query["label_path"],
                label_rule=ep.query.get("mask_rule", ep.target_label_rule),
                runtime_transform=runtime_cfg,
                tta={"enabled": False},
                stability_setting=str(stability_cfg.get("stability_setting", "baseline")),
                query_transform=stability_cfg.get("query_transform_meta"),
                support_transform=stability_cfg.get("support_transform_meta"),
                eval_slices=eval_slices,
                predicted_slices=predicted_slices,
                slice_idx=slice_idx,
                inference_metadata=inference_metadata,
                output_subdir=_fold_output_subdir(ep),
            )
            row = {
                "episode_id": ep.episode_id,
                "dataset": ep.dataset,
                "task": ep.task,
                "case_id": ep.query["case_id"],
                "latency_ms": latency_ms,
                "prediction_path": pred_path,
                "predicted_slices": json.dumps(predicted_slices),
                "eval_slices": json.dumps(eval_slices),
                "metric_slices": json.dumps(predicted_slices or eval_slices),
            }
            row.update({name: metrics.get(name, "") for name in metric_names})
            csv_writer.writerow(row)
        if query_feature_cache.enabled and query_feature_cache.mode == "disk" and query_feature_cache.cleanup_after_task:
            for task_dir in query_cache_task_dirs:
                shutil.rmtree(task_dir, ignore_errors=True)
    _write_resolved_config(writer, experiment=cfg, dataset_protocols=[], resolved_paths={"experiment": str(experiment_path)})
    return results_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MICS experiment using the built-in MICS model backend.")
    parser.add_argument("--experiment", required=True, help="Experiment YAML path.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path config YAML.")
    parser.add_argument("--base-dir", default=None, help="Override base_dir in experiment YAML.")
    args = parser.parse_args()
    result = run_experiment(args.experiment, config_path=args.config, override_base_dir=args.base_dir)
    print(f"Wrote metrics: {result}")


if __name__ == "__main__":
    main()
