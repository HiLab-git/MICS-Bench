from __future__ import annotations

import ast
import re
from typing import Mapping

import numpy as np


def remap_labels(label: np.ndarray, mapping: Mapping[int | str, int] | None) -> np.ndarray:
    if not mapping:
        return label.astype(np.uint8, copy=False)
    normalized_mapping = {int(src): int(dst) for src, dst in mapping.items()}
    positive_dsts = {dst for dst in normalized_mapping.values() if dst > 0}
    positive_srcs = {src for src, dst in normalized_mapping.items() if dst > 0}
    if positive_dsts == {1} and positive_srcs == {1} and int(np.max(label)) > 1:
        return (label > 0).astype(np.uint8)
    out = np.zeros_like(label, dtype=np.uint8)
    for src, dst in normalized_mapping.items():
        out[label == src] = dst
    return out


def rgb_to_index(mask: np.ndarray, mapping: Mapping[str, int] | None) -> np.ndarray:
    if mask.ndim != 3 or mask.shape[-1] < 3 or not mapping:
        if mask.ndim == 3 and mask.shape[-1] in (3, 4) and not mapping:
            return np.any(mask[..., :3] > 0, axis=-1).astype(np.uint8)
        return mask
    out = np.zeros(mask.shape[:2], dtype=np.uint8)
    for color, label_id in mapping.items():
        vals = tuple(int(x) for x in re.findall(r"\d+", str(color))[:3])
        if len(vals) != 3:
            continue
        out[np.all(mask[..., :3] == vals, axis=-1)] = int(label_id)
    return out


def apply_label_rule(label: np.ndarray, rule: str | int | list[int] | tuple[int, ...] | None) -> np.ndarray:
    """Apply a restricted label rule and return binary uint8 mask."""
    if rule is None:
        return (label > 0).astype(np.uint8)
    if isinstance(rule, int):
        return (label == rule).astype(np.uint8)
    if isinstance(rule, (list, tuple)):
        return np.isin(label, [int(x) for x in rule]).astype(np.uint8)

    text = str(rule).strip()
    if text in {"foreground", "label > 0", ">0"}:
        return (label > 0).astype(np.uint8)

    m = re.fullmatch(r"label\s*==\s*(-?\d+)", text)
    if m:
        return (label == int(m.group(1))).astype(np.uint8)

    m = re.fullmatch(r"label\s*!=\s*(-?\d+)", text)
    if m:
        return (label != int(m.group(1))).astype(np.uint8)

    m = re.fullmatch(r"label\s+in\s+(\[[^\]]+\]|\([^\)]+\))", text)
    if m:
        values = ast.literal_eval(m.group(1))
        return np.isin(label, [int(x) for x in values]).astype(np.uint8)

    raise ValueError(f"Unsupported label rule: {rule!r}")

