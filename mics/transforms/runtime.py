from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from mics.transforms.letterbox import (
    LetterboxState,
    apply_letterbox_chw,
    compute_letterbox_params,
    invert_letterbox_hw,
)

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - inference still requires torch
    torch = None
    F = None


@dataclass
class TransformState:
    original_shape: tuple[int, ...]
    tensor_shape: tuple[int, ...]
    resize: tuple[int, int] | None = None
    letterbox: LetterboxState | None = None


def to_chw(array: np.ndarray, *, is_mask: bool = False):
    arr = np.asarray(array)
    if arr.ndim == 4:
        arr = arr[..., arr.shape[-1] // 2] if arr.shape[-1] <= 8 else arr[arr.shape[0] // 2]
    if arr.ndim == 3 and not is_mask:
        if arr.shape[-1] in (1, 3, 4):
            arr = np.moveaxis(arr[..., :3], -1, 0)
        elif arr.shape[0] in (1, 3):
            pass
        else:
            arr = arr[:1]
    elif arr.ndim == 3 and is_mask:
        if arr.shape[-1] in (1, 3, 4) and arr.shape[-1] < arr.shape[0]:
            arr = arr[..., 0]
        elif arr.shape[0] > 1 and arr.shape[0] <= 8 and arr.shape[0] < min(arr.shape[-2:]):
            arr = arr[0]
        else:
            arr = arr[arr.shape[0] // 2] if arr.shape[0] > 1 else arr.squeeze(0)
    elif arr.ndim == 2 and not is_mask:
        arr = arr[None, ...]
    elif arr.ndim != 2:
        arr = np.squeeze(arr)
    if torch is None:
        tensor = np.ascontiguousarray(arr)
        if is_mask:
            if tensor.ndim == 3:
                tensor = tensor[0]
            return tensor.astype(np.int64, copy=False)
        tensor = tensor.astype(np.float32, copy=False)
        if tensor.ndim == 2:
            tensor = tensor[None, ...]
        if tensor.shape[0] == 1:
            tensor = np.repeat(tensor, 3, axis=0)
        elif tensor.shape[0] > 3:
            tensor = tensor[:3]
        return tensor

    tensor = torch.from_numpy(np.ascontiguousarray(arr))
    if is_mask:
        if tensor.ndim == 3:
            tensor = tensor[0]
        return tensor.long()
    tensor = tensor.float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[0] == 1:
        tensor = tensor.repeat(3, 1, 1)
    elif tensor.shape[0] > 3:
        tensor = tensor[:3]
    return tensor


class RuntimeTransform:
    """Model-input transform. Canonical data remains untouched."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or {}
        resize = self.cfg.get("resize")
        self.resize = tuple(int(x) for x in resize) if resize else None
        self.tensor_only = bool(self.cfg.get("tensor_only", False))
        self.active_resize = None if self.tensor_only else self.resize
        self.normalization = self.cfg.get("normalization", "minmax")
        raw_intensity_spec = self.cfg.get("intensity_spec") or self.cfg.get("intensity_rule")
        self.intensity_spec = dict(raw_intensity_spec) if isinstance(raw_intensity_spec, dict) else None
        letterbox_cfg = self.cfg.get("letterbox") if isinstance(self.cfg.get("letterbox"), dict) else {}
        self.letterbox_enabled = bool(letterbox_cfg.get("enabled", False))
        self.letterbox_target = letterbox_cfg.get("target")
        self.letterbox_align = str(letterbox_cfg.get("align", "center"))
        self.letterbox_pad_value = letterbox_cfg.get("pad_value", "min")
        if self.letterbox_enabled and self.active_resize:
            raise ValueError("runtime.resize and runtime.letterbox cannot be enabled together")
        if self.letterbox_enabled and (
            not isinstance(self.letterbox_target, int) or int(self.letterbox_target) <= 0
        ):
            raise ValueError(f"runtime.letterbox.target must be a positive integer, got: {self.letterbox_target}")

    def _maybe_letterbox(self, tensor, *, is_mask: bool) -> tuple[Any, LetterboxState | None]:
        if not self.letterbox_enabled:
            return tensor, None
        h, w = tuple(int(x) for x in tensor.shape[-2:])
        target = int(self.letterbox_target)
        lb_state = compute_letterbox_params(h, w, target=target, align=self.letterbox_align)
        lb_tensor = apply_letterbox_chw(
            tensor,
            lb_state,
            is_mask=is_mask,
            pad_value=self.letterbox_pad_value,
        )
        return lb_tensor, lb_state

    def image(self, array: np.ndarray):
        tensor = to_chw(array, is_mask=False)
        tensor, lb_state = self._maybe_letterbox(tensor, is_mask=False)
        state = TransformState(
            original_shape=tuple(array.shape),
            tensor_shape=tuple(tensor.shape),
            resize=self.active_resize,
            letterbox=lb_state,
        )
        tensor = self._normalize(tensor)
        if self.active_resize and tuple(tensor.shape[-2:]) != self.active_resize:
            if torch is not None and isinstance(tensor, torch.Tensor):
                tensor = F.interpolate(tensor[None], size=self.active_resize, mode="bilinear", align_corners=False)[0]
            else:
                tensor = _resize_chw_np(tensor, self.active_resize)
        return tensor, state

    def mask(self, array: np.ndarray):
        tensor = to_chw(array, is_mask=True)
        tensor, lb_state = self._maybe_letterbox(tensor, is_mask=True)
        state = TransformState(
            original_shape=tuple(array.shape),
            tensor_shape=tuple(tensor.shape),
            resize=self.active_resize,
            letterbox=lb_state,
        )
        if self.active_resize and tuple(tensor.shape[-2:]) != self.active_resize:
            if torch is not None and isinstance(tensor, torch.Tensor):
                tensor = F.interpolate(tensor.float()[None, None], size=self.active_resize, mode="nearest")[0, 0].long()
            else:
                tensor = _resize_hw_np(tensor, self.active_resize).astype(np.int64, copy=False)
        return tensor, state

    def inverse_mask(self, mask, state: TransformState) -> np.ndarray:
        if state.letterbox is not None:
            target_hw = state.letterbox.original_hw
        elif len(state.original_shape) == 2:
            target_hw = state.original_shape
        else:
            target_hw = state.tensor_shape[-2:]
        tensor_like = mask
        if state.letterbox is not None:
            tensor_like = invert_letterbox_hw(tensor_like, state.letterbox, mode="nearest")
        if torch is not None and isinstance(tensor_like, torch.Tensor):
            tensor = tensor_like
            if tensor.ndim == 3:
                tensor = tensor.squeeze(0)
            if tuple(tensor.shape[-2:]) != tuple(target_hw):
                tensor = F.interpolate(tensor.float()[None, None], size=target_hw, mode="nearest")[0, 0]
            return tensor.cpu().numpy().astype(np.uint8)

        tensor = np.asarray(tensor_like)
        if tensor.ndim == 3:
            tensor = np.squeeze(tensor, axis=0) if tensor.shape[0] == 1 else tensor[0]
        if tuple(tensor.shape[-2:]) != tuple(target_hw):
            tensor = _resize_hw_np(tensor, target_hw)
        return tensor.astype(np.uint8, copy=False)

    def inverse_map(self, pred_map, state: TransformState) -> np.ndarray:
        if state.letterbox is not None:
            target_hw = state.letterbox.original_hw
        elif len(state.original_shape) == 2:
            target_hw = state.original_shape
        else:
            target_hw = state.tensor_shape[-2:]
        tensor_like = pred_map
        if state.letterbox is not None:
            tensor_like = invert_letterbox_hw(tensor_like, state.letterbox, mode="bilinear")
        if torch is not None and isinstance(tensor_like, torch.Tensor):
            tensor = tensor_like.float()
            if tensor.ndim == 3:
                tensor = tensor.squeeze(0)
            if tuple(tensor.shape[-2:]) != tuple(target_hw):
                tensor = F.interpolate(tensor[None, None], size=target_hw, mode="bilinear", align_corners=False)[0, 0]
            return tensor.cpu().numpy().astype(np.float32, copy=False)

        arr = np.asarray(tensor_like, dtype=np.float32)
        if arr.ndim == 3:
            arr = np.squeeze(arr, axis=0) if arr.shape[0] == 1 else arr[0]
        if tuple(arr.shape[-2:]) != tuple(target_hw):
            if torch is not None:
                ten = torch.from_numpy(arr).float()
                ten = F.interpolate(ten[None, None], size=target_hw, mode="bilinear", align_corners=False)[0, 0]
                arr = ten.cpu().numpy()
            else:
                arr = _resize_hw_np(arr, target_hw).astype(np.float32, copy=False)
        return arr.astype(np.float32, copy=False)

    def _normalize(self, tensor):
        mode = self.normalization
        if mode == "modality_preprocess":
            return self._apply_intensity_preprocess(tensor)
        if mode in (None, "none", "model_default"):
            return tensor
        if mode == "minmax":
            if torch is not None and isinstance(tensor, torch.Tensor):
                mn, mx = tensor.amin(), tensor.amax()
                if float(mx - mn) > 1e-8:
                    return (tensor - mn) / (mx - mn)
                return torch.zeros_like(tensor)
            mn, mx = np.amin(tensor), np.amax(tensor)
            if float(mx - mn) > 1e-8:
                return (tensor - mn) / (mx - mn)
            return np.zeros_like(tensor)
        if mode == "zscore":
            if torch is not None and isinstance(tensor, torch.Tensor):
                mean, std = tensor.mean(), tensor.std()
                if float(std) > 1e-8:
                    return (tensor - mean) / std
                return torch.zeros_like(tensor)
            mean, std = np.mean(tensor), np.std(tensor)
            if float(std) > 1e-8:
                return (tensor - mean) / std
            return np.zeros_like(tensor)
        raise ValueError(f"Unsupported normalization: {mode}")

    def _apply_intensity_preprocess(self, tensor):
        spec = dict(self.intensity_spec or {})
        mode = str(spec.get("mode", "minmax")).strip().lower()
        value_range = spec.get("range")
        out = tensor
        if mode == "clip":
            lo, hi = _coerce_range_pair(value_range, default=(-150.0, 350.0))
            out = _clip_values(out, lo, hi)
            return _minmax_normalize(out)
        if mode == "percentile":
            p_lo, p_hi = _coerce_range_pair(value_range, default=(1.0, 99.0))
            lo, hi = _percentile_bounds(out, p_lo, p_hi)
            out = _clip_values(out, lo, hi)
            return _minmax_normalize(out)
        if mode == "minmax":
            return _minmax_normalize(out)
        if mode == "zscore":
            return _zscore_normalize(out)
        if mode in {"none", "model_default"}:
            return out
        raise ValueError(f"Unsupported intensity preprocess mode: {mode}")


def _resize_hw_np(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    h, w = array.shape[-2:]
    out_h, out_w = int(size[0]), int(size[1])
    y = np.linspace(0, h - 1, out_h).round().astype(np.int64)
    x = np.linspace(0, w - 1, out_w).round().astype(np.int64)
    return array[..., y[:, None], x]


def _resize_chw_np(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return _resize_hw_np(array, size).astype(array.dtype, copy=False)


def _coerce_range_pair(value: Any, default: tuple[float, float]) -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        lo = float(value[0])
        hi = float(value[1])
    else:
        lo, hi = float(default[0]), float(default[1])
    if hi < lo:
        lo, hi = hi, lo
    return lo, hi


def _clip_values(x, lo: float, hi: float):
    if torch is not None and isinstance(x, torch.Tensor):
        return torch.clamp(x, min=float(lo), max=float(hi))
    arr = np.asarray(x)
    return np.clip(arr, float(lo), float(hi))


def _percentile_bounds(x, p_lo: float, p_hi: float) -> tuple[float, float]:
    p_lo = float(np.clip(p_lo, 0.0, 100.0))
    p_hi = float(np.clip(p_hi, 0.0, 100.0))
    if p_hi < p_lo:
        p_lo, p_hi = p_hi, p_lo
    if torch is not None and isinstance(x, torch.Tensor):
        q = torch.quantile(x.float().reshape(-1), torch.tensor([p_lo / 100.0, p_hi / 100.0], device=x.device))
        return float(q[0].item()), float(q[1].item())
    arr = np.asarray(x, dtype=np.float32)
    q = np.percentile(arr.reshape(-1), [p_lo, p_hi])
    return float(q[0]), float(q[1])


def _minmax_normalize(x):
    if torch is not None and isinstance(x, torch.Tensor):
        mn, mx = x.amin(), x.amax()
        if float(mx - mn) > 1e-8:
            return (x - mn) / (mx - mn)
        return torch.zeros_like(x)
    arr = np.asarray(x)
    mn, mx = np.amin(arr), np.amax(arr)
    if float(mx - mn) > 1e-8:
        return (arr - mn) / (mx - mn)
    return np.zeros_like(arr)


def _zscore_normalize(x):
    if torch is not None and isinstance(x, torch.Tensor):
        mean, std = x.mean(), x.std()
        if float(std) > 1e-8:
            return (x - mean) / std
        return torch.zeros_like(x)
    arr = np.asarray(x)
    mean, std = np.mean(arr), np.std(arr)
    if float(std) > 1e-8:
        return (arr - mean) / std
    return np.zeros_like(arr)
