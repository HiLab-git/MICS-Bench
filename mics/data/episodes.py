from __future__ import annotations

import json
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Iterator


@dataclass
class Episode:
    episode_id: str
    dataset: str
    task: str
    target_label_rule: str
    support: list[dict[str, Any]]
    query: dict[str, Any]
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Episode":
        return cls(
            episode_id=data["episode_id"],
            dataset=data["dataset"],
            task=data["task"],
            target_label_rule=data.get("target_label_rule") or data.get("label_rule") or data["query"].get("mask_rule"),
            support=list(data.get("support", [])),
            query=dict(data["query"]),
            metadata=dict(data.get("metadata", {})),
        )


class EpisodeStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def iter_episodes(self) -> Iterator[Episode]:
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield Episode.from_dict(json.loads(line))

    def write(self, episodes: list[Episode]) -> int:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps(ep.__dict__, ensure_ascii=False) + "\n")
        return len(episodes)


def _is_volume_dimension(dimension: str | None) -> bool:
    return str(dimension or "2D").upper() in {"3D", "4D"}


def _patient_id(rec: dict[str, Any]) -> str:
    return str(rec.get("patient_id") or rec.get("original_case_id"))


def _support_slice_cap(num_shots: int, max_support_slices_per_patient: int | None) -> int:
    cap = int(num_shots)
    if max_support_slices_per_patient is not None and int(max_support_slices_per_patient) > 0:
        cap = min(cap, int(max_support_slices_per_patient))
    return cap


def _median_slice(valid_slices: list[int]) -> int | None:
    if not valid_slices:
        return None
    ordered = sorted(int(z) for z in valid_slices)
    return ordered[len(ordered) // 2]


def _sorted_patient_ids(records: list[dict[str, Any]], sort_policy: str) -> list[str]:
    patient_ids = {_patient_id(r) for r in records}
    if sort_policy != "pid_lex":
        raise ValueError(f"Unsupported query_sort_policy: {sort_policy}")
    return sorted(patient_ids)


def _pid_to_record(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    sorted_records = sorted(records, key=lambda r: str(r.get("original_case_id", "")))
    out: dict[str, dict[str, Any]] = {}
    for rec in sorted_records:
        out.setdefault(_patient_id(rec), rec)
    return out


def _center_subset(items: list[str], k: int) -> list[str]:
    if k >= len(items):
        return list(items)
    start = max(0, (len(items) - k) // 2)
    return items[start : start + k]


def _build_support_item(
    sr: dict[str, Any],
    task: str,
    *,
    slice_idx: int | None,
    selected_support_slices: list[int],
) -> dict[str, Any] | None:
    if task not in sr.get("tasks", {}) or sr["tasks"][task].get("exclude_from_eval"):
        return None
    task_rec = sr["tasks"][task]
    return {
        "patient_id": _patient_id(sr),
        "case_id": sr["original_case_id"],
        "sample_id": sr["sample_id"],
        "image_path": sr["image_paths"]["default"],
        "label_path": sr["label_path"],
        "mask_rule": task_rec["label_rule"],
        "valid_slices": task_rec.get("valid_slices", []),
        "slice_idx": slice_idx,
        "selected_support_slices": selected_support_slices,
    }


def build_auto_episodes(
    records: list[dict[str, Any]],
    *,
    num_shots: int = 1,
    shot: int | None = None,
    max_folds: int | None = None,
    dimension: str = "2D",
    max_support_slices_per_patient: int | None = None,
    seed: int = 0,
    support_pool_size: int | None = None,
    support_pool_n: int | None = None,
    support_folds: int | None = None,
    num_support_folds: int | None = None,
    query_exclusion_scope: str = "nested_support_pool",
    query_num: int | None = None,
    query_sort_policy: str = "pid_lex",
    support_subset_policy: str = "center",
    support_mode: str = "patient_shot",
    support_pool_patient_ids: list[str] | None = None,
    query_pool_patient_ids: list[str] | None = None,
) -> list[Episode]:
    effective_shot = int(shot) if shot is not None else int(num_shots)
    if effective_shot <= 0:
        raise ValueError("shot must be > 0")
    if query_exclusion_scope != "nested_support_pool":
        raise ValueError(
            f"Unsupported query_exclusion_scope in v1: {query_exclusion_scope}; "
            "only 'nested_support_pool' is supported"
        )
    usable = [r for r in records if r.get("label_path") and r.get("image_paths") and r.get("tasks")]
    episodes: list[Episode] = []
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for rec in usable:
        by_dataset.setdefault(rec["dataset"], []).append(rec)

    volume_mode = _is_volume_dimension(dimension)
    resolved_support_pool_size = support_pool_n if support_pool_n is not None else support_pool_size
    support_pool_size = int(resolved_support_pool_size or effective_shot)
    if support_pool_size <= 0:
        raise ValueError("support_pool_size must be > 0")
    for dataset, ds_records in by_dataset.items():
        task_names = sorted({t for rec in ds_records for t in rec.get("tasks", {})})
        for task in task_names:
            full_foreground_pool = [
                rec
                for rec in ds_records
                if task in rec.get("tasks", {}) and not rec["tasks"][task].get("exclude_from_eval")
            ]
            if not full_foreground_pool:
                continue
            pid_to_rec = _pid_to_record(full_foreground_pool)
            full_pool_pids = _sorted_patient_ids(full_foreground_pool, "pid_lex")
            full_pool_pid_set = set(full_pool_pids)
            candidate_support_pids = (
                sorted({str(pid) for pid in support_pool_patient_ids if str(pid) in full_pool_pid_set})
                if support_pool_patient_ids is not None
                else list(full_pool_pids)
            )
            if not candidate_support_pids:
                raise ValueError(f"empty support candidate pool for dataset={dataset} task={task}")
            support_n = min(support_pool_size, len(candidate_support_pids))
            support_n = max(1, support_n)
            shuffled = list(candidate_support_pids)
            random.Random(int(seed)).shuffle(shuffled)
            support_pool_pids = sorted(shuffled[:support_n])
            if query_pool_patient_ids is not None:
                query_candidates = sorted({str(pid) for pid in query_pool_patient_ids if str(pid) in full_pool_pid_set})
                query_pool_pids = [pid for pid in query_candidates if pid not in set(support_pool_pids)]
            else:
                query_pool_pids = [pid for pid in full_pool_pids if pid not in set(support_pool_pids)]
            if not query_pool_pids:
                raise ValueError(
                    f"empty query_pool for dataset={dataset} task={task} "
                    f"after excluding support_pool_n={support_pool_pids}"
                )
            warnings: list[str] = []
            truncated = False
            requested_query_num = query_num
            if query_sort_policy == "pid_lex":
                query_pool_pids = sorted(query_pool_pids)
            else:
                raise ValueError(f"Unsupported query_sort_policy: {query_sort_policy}")
            if requested_query_num is None:
                capped_query_pids = list(query_pool_pids)
            else:
                req = int(requested_query_num)
                if req < len(query_pool_pids):
                    capped_query_pids = query_pool_pids[:req]
                    truncated = True
                else:
                    capped_query_pids = list(query_pool_pids)
                    if req > len(query_pool_pids):
                        warnings.append(
                            f"query_num {req} exceeds available {len(query_pool_pids)}; using full query_pool"
                        )
            if not capped_query_pids:
                raise ValueError(f"empty capped query pool for dataset={dataset} task={task}")

            requested_support_folds = (
                num_support_folds if num_support_folds is not None else support_folds
            )
            if effective_shot == 1:
                default_one_shot_folds = len(support_pool_pids)
                one_shot_folds = (
                    int(requested_support_folds)
                    if requested_support_folds is not None
                    else default_one_shot_folds
                )
                if one_shot_folds <= 0:
                    raise ValueError("num_support_folds/support_folds must be > 0")
                fold_support_sets = [[pid] for pid in support_pool_pids[:one_shot_folds]]
            else:
                k = min(effective_shot, len(support_pool_pids))
                if support_subset_policy == "center":
                    base_subset = _center_subset(support_pool_pids, k)
                    kshot_folds = int(requested_support_folds) if requested_support_folds is not None else 1
                    if kshot_folds <= 0:
                        raise ValueError("num_support_folds/support_folds must be > 0")
                    fold_support_sets = [list(base_subset) for _ in range(kshot_folds)]
                elif support_subset_policy == "combinations":
                    fold_support_sets = [list(combo) for combo in combinations(support_pool_pids, k)]
                    if requested_support_folds is not None:
                        requested = int(requested_support_folds)
                        if requested <= 0:
                            raise ValueError("num_support_folds/support_folds must be > 0")
                        fold_support_sets = fold_support_sets[:requested]
                else:
                    raise ValueError(f"Unsupported support_subset_policy in v1: {support_subset_policy}")
            if max_folds is not None:
                fold_support_sets = fold_support_sets[: max(0, int(max_folds))]

            for fold, fold_support_pids in enumerate(fold_support_sets):
                support_items: list[dict[str, Any]] = []
                support_slice_indices: dict[str, list[int]] = {}
                if volume_mode and support_mode == "slice_shot" and effective_shot > 1:
                    base_pid = fold_support_pids[0]
                    base_rec = pid_to_rec[base_pid]
                    valid_slices = base_rec["tasks"][task].get("valid_slices") or []
                    selected = sorted(int(z) for z in valid_slices)[
                        : _support_slice_cap(effective_shot, max_support_slices_per_patient)
                    ]
                    for z in selected:
                        item = _build_support_item(base_rec, task, slice_idx=int(z), selected_support_slices=selected)
                        if item is not None:
                            support_items.append(item)
                    support_slice_indices[str(base_pid)] = [int(z) for z in selected]
                else:
                    for support_pid in fold_support_pids:
                        sr = pid_to_rec[support_pid]
                        valid_slices = [int(z) for z in (sr["tasks"][task].get("valid_slices") or [])]
                        support_slice = _median_slice(valid_slices) if volume_mode else (valid_slices[0] if valid_slices else None)
                        selected = [int(support_slice)] if support_slice is not None else []
                        item = _build_support_item(sr, task, slice_idx=support_slice, selected_support_slices=selected)
                        if item is not None:
                            support_items.append(item)
                            support_slice_indices[str(support_pid)] = [int(z) for z in selected]
                if len(support_items) != min(effective_shot, len(fold_support_pids)) and not (
                    volume_mode and support_mode == "slice_shot"
                ):
                    continue

                for query_pid in capped_query_pids:
                    query_rec = pid_to_rec[query_pid]
                    task_rec = query_rec["tasks"][task]
                    query_slices = [int(z) for z in (task_rec.get("valid_slices") or [])]
                    query_slice = _median_slice(query_slices) if volume_mode else (query_slices[0] if query_slices else None)
                    episodes.append(
                        Episode(
                            episode_id=f"{dataset}_{task}_fold{fold}_seed{seed}_{query_rec['original_case_id']}",
                            dataset=dataset,
                            task=task,
                            target_label_rule=task_rec["label_rule"],
                            support=support_items,
                            query={
                                "patient_id": _patient_id(query_rec),
                                "case_id": query_rec["original_case_id"],
                                "sample_id": query_rec["sample_id"],
                                "image_path": query_rec["image_paths"]["default"],
                                "label_path": query_rec["label_path"],
                                "mask_rule": task_rec["label_rule"],
                                "valid_slices": task_rec.get("valid_slices", []),
                                "slice_idx": query_slice,
                            },
                            metadata={
                                "fold": fold,
                                "seed": int(seed),
                                "shot": int(effective_shot),
                                "support_pool_size": int(support_pool_size),
                                "support_pool_patient_ids": support_pool_pids,
                                "support_patient_ids": fold_support_pids,
                                "query_patient_ids": capped_query_pids,
                                "query_exclusion_patient_ids": support_pool_pids,
                                "query_pool_size_full": len(query_pool_pids),
                                "query_num_requested": requested_query_num,
                                "query_num_effective": len(capped_query_pids),
                                "query_num_truncated": truncated,
                                "query_sort_policy": query_sort_policy,
                                "query_exclusion_scope": query_exclusion_scope,
                                "support_subset_policy": support_subset_policy,
                                "support_mode": support_mode,
                                "slice_selection_policy": "center",
                                "support_slice_indices": support_slice_indices,
                                "warnings": warnings,
                            },
                        )
                    )
    return episodes
