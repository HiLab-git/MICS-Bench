from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def _append_jsonl(path: Path, line: str) -> None:
    # s3mount returns EPERM on O_APPEND and sometimes on unlink/truncate.
    payload = line if line.endswith("\n") else line + "\n"
    previous = ""
    if path.exists():
        try:
            previous = path.read_text(encoding="utf-8")
        except OSError:
            previous = ""
        try:
            path.unlink()
        except OSError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(previous + payload, encoding="utf-8")

from mics.core.paths import ProjectPaths
from mics.data.io import read_image, write_image


class PredictionWriter:
    """Write canonical-space binary predictions and their manifest records."""

    def __init__(
        self,
        paths: ProjectPaths,
        experiment_name: str,
        *,
        output_root: str | Path | None = None,
        model_alias: str | None = None,
    ):
        self.paths = paths
        self.experiment_name = experiment_name
        self.model_alias = model_alias
        if output_root is not None:
            resolved = paths.resolve(output_root)
            self.root = resolved if resolved is not None else paths.predictions / experiment_name
        else:
            self.root = paths.predictions / experiment_name
        if model_alias:
            self.root = self.root / model_alias
        self.manifest_path = self.root / "prediction_manifest.jsonl"
        self.manifest_scope = os.environ.get("MICS_MANIFEST_SCOPE", "model").strip().lower()
        self.resolved_config_path = self.root / "resolved_config.yaml"
        self.root.mkdir(parents=True, exist_ok=True)

    def task_dir(self, dataset: str, task: str) -> Path:
        task_key = f"{dataset}_{task}"
        out = self.root / task_key
        out.mkdir(parents=True, exist_ok=True)
        return out

    @staticmethod
    def _sanitize_output_subdir(output_subdir: str) -> Path:
        subdir = Path(str(output_subdir).strip())
        if str(subdir) == "":
            raise ValueError("output_subdir must not be empty")
        if subdir.is_absolute():
            raise ValueError("output_subdir must be a relative path")
        if any(part in ("", ".", "..") for part in subdir.parts):
            raise ValueError(f"invalid output_subdir: {output_subdir}")
        return subdir

    def save(
        self,
        *,
        case_id: str,
        dataset: str,
        task: str,
        prediction: np.ndarray,
        canonical_label_path: str | Path,
        label_rule: str,
        runtime_transform: dict[str, Any],
        tta: dict[str, Any] | None = None,
        stability_setting: str | None = None,
        query_transform: dict[str, Any] | None = None,
        support_transform: dict[str, Any] | None = None,
        eval_slices: list[int] | None = None,
        predicted_slices: list[int] | None = None,
        slice_idx: int | None = None,
        inference_metadata: dict[str, Any] | None = None,
        output_subdir: str | None = None,
    ) -> Path:
        label_abs = self.paths.resolve(canonical_label_path)
        if label_abs is None:
            raise ValueError("canonical_label_path is required")
        label_ref = read_image(label_abs, as_label=True)
        label_name = str(label_abs).lower()
        if label_name.endswith((".nii", ".nii.gz")):
            ext = ".nii.gz"
        elif label_name.endswith(".npy"):
            ext = ".npy"
        else:
            ext = ".tif"
        task_dir = self.task_dir(dataset, task)
        output_dir = task_dir
        if output_subdir:
            output_dir = task_dir / self._sanitize_output_subdir(output_subdir)
            output_dir.mkdir(parents=True, exist_ok=True)
        pred_path = output_dir / f"{case_id}_pred{ext}"
        pred = np.asarray(prediction).astype(np.uint8)
        eval_slice_list = [int(z) for z in (eval_slices or [])]
        predicted_slice_list = [int(z) for z in predicted_slices] if predicted_slices is not None else None
        if label_ref.array.ndim >= 3 and pred.ndim == 2:
            if predicted_slice_list is not None:
                z_indices = predicted_slice_list
            elif slice_idx is not None:
                z_indices = [int(slice_idx)]
            elif len(eval_slice_list) == 1:
                z_indices = eval_slice_list
            else:
                raise ValueError(
                    "2D prediction for a 3D label requires exactly one predicted slice; "
                    "refusing to broadcast one slice across eval_slices."
                )
            full_pred = np.zeros_like(label_ref.array, dtype=np.uint8)
            for z in z_indices:
                slice_shape = label_ref.array[int(z), ...].shape
                if pred.shape != slice_shape:
                    from mics.transforms.runtime import _resize_hw_np

                    slice_pred = _resize_hw_np(pred, slice_shape)
                else:
                    slice_pred = pred
                full_pred[int(z), ...] = slice_pred
            pred = full_pred
            predicted_slice_list = z_indices
        elif predicted_slice_list is None:
            predicted_slice_list = [int(slice_idx)] if slice_idx is not None else []
        if label_ref.array.ndim == 2:
            if pred.ndim != 2:
                raise ValueError(
                    f"2D label expects 2D prediction, got prediction shape {list(pred.shape)} for label shape {list(label_ref.array.shape)}"
                )
            if pred.shape != label_ref.array.shape:
                from mics.transforms.runtime import _resize_hw_np

                pred = _resize_hw_np(pred, tuple(int(x) for x in label_ref.array.shape)).astype(np.uint8, copy=False)
        elif pred.shape != label_ref.array.shape:
            raise ValueError(
                f"3D prediction shape {list(pred.shape)} does not match canonical label shape {list(label_ref.array.shape)}"
            )
        write_image(pred_path, pred, reference=label_ref, dtype="uint8")
        record = {
            "sample_id": f"{case_id}_{task}",
            "case_id": case_id,
            "dataset": dataset,
            "task": task,
            "model": self.model_alias,
            "target_type": "binary_region",
            "prediction_path": str(pred_path.relative_to(self.paths.base_dir)),
            "canonical_label_path": str(Path(canonical_label_path)),
            "label_rule": label_rule,
            "canonical_shape": list(label_ref.array.shape),
            "prediction_shape": list(pred.shape),
            "predicted_slices": predicted_slice_list,
            "eval_slices": eval_slice_list,
            "metric_slices": predicted_slice_list if predicted_slice_list else eval_slice_list,
            "runtime_transform": runtime_transform,
            "tta": tta or {"enabled": False},
            "stability_setting": stability_setting,
            "query_transform": query_transform or {},
            "support_transform": support_transform or {},
            "inference_metadata": inference_metadata or {},
            "prediction_space": "canonical_volume",
            "inverse_transform_applied": True,
            "eval_protocol": "valid_slice_only" if predicted_slice_list or eval_slice_list else "full_volume",
        }
        record_line = json.dumps(record, ensure_ascii=False)
        if output_subdir:
            episode_manifest_path = output_dir / "prediction_manifest.jsonl"
            _append_jsonl(episode_manifest_path, record_line)
        manifest_path = task_dir / "prediction_manifest.jsonl" if self.manifest_scope == "task" else self.manifest_path
        try:
            _append_jsonl(manifest_path, record_line)
        except OSError:
            # Fold manifests are what the plots read. The run-level file is optional.
            pass
        return pred_path
