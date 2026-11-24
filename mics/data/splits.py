from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def case_ids_from_records(records: list[dict[str, Any]], dataset_filter: set[str] | None = None) -> list[str]:
    case_ids = []
    for rec in records:
        if dataset_filter and rec.get("dataset") not in dataset_filter:
            continue
        case_id = rec.get("original_case_id") or rec.get("case_id")
        if case_id is not None:
            case_ids.append(str(case_id))
    return sorted(set(case_ids))


def build_train_val_test_split(
    records: list[dict[str, Any]],
    *,
    seed: int = 0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    dataset_filter: set[str] | None = None,
) -> dict[str, Any]:
    case_ids = case_ids_from_records(records, dataset_filter)
    rng = random.Random(seed)
    rng.shuffle(case_ids)
    n = len(case_ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    train = sorted(case_ids[:n_train])
    val = sorted(case_ids[n_train : n_train + n_val])
    test = sorted(case_ids[n_train + n_val :])
    split = {
        "split_name": f"split_seed_{seed}",
        "split_level": "original_case_id",
        "seed": seed,
        "train": train,
        "val": val,
        "test": test,
    }
    split["leakage_check"] = check_split_leakage(split)
    return split


def build_fewshot_split(
    records: list[dict[str, Any]],
    *,
    seed: int = 0,
    support_size: int = 1,
    query_size: int | None = None,
    dataset_filter: set[str] | None = None,
) -> dict[str, Any]:
    case_ids = case_ids_from_records(records, dataset_filter)
    rng = random.Random(seed)
    rng.shuffle(case_ids)
    support = sorted(case_ids[:support_size])
    remaining = case_ids[support_size:]
    query = sorted(remaining if query_size is None else remaining[:query_size])
    split = {
        "split_name": f"fewshot_seed_{seed}",
        "split_level": "original_case_id",
        "seed": seed,
        "support": support,
        "query": query,
        "exclude": [],
    }
    split["leakage_check"] = check_split_leakage(split)
    return split


def check_split_leakage(split: dict[str, Any]) -> dict[str, Any]:
    pools = {
        key: set(map(str, split.get(key, [])))
        for key in ("train", "val", "test", "support", "query")
        if key in split
    }
    overlaps = []
    keys = list(pools)
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            inter = sorted(pools[left] & pools[right])
            if inter:
                overlaps.append({"left": left, "right": right, "case_ids": inter})
    return {
        "passed": not overlaps,
        "overlaps": overlaps,
        "pool_sizes": {k: len(v) for k, v in pools.items()},
    }


def write_split(path: str | Path, split: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    return out

