from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except Exception:  # pragma: no cover - inference still requires torch
    torch = None
    F = None


@dataclass
class LetterboxState:
    original_hw: tuple[int, int]
    content_hw: tuple[int, int]
    canvas_hw: tuple[int, int]
    pad_top: int
    pad_left: int
    scale: float
    pad_fill: float = 0.0


def compute_letterbox_params(h: int, w: int, target: int, align: str = "center") -> LetterboxState:
    src_h = int(h)
    src_w = int(w)
    tgt = int(target)
    if src_h <= 0 or src_w <= 0:
        raise ValueError(f"Invalid source size for letterbox: {(src_h, src_w)}")
    if tgt <= 0:
        raise ValueError(f"Invalid letterbox target: {tgt}")
    scale = min(float(tgt) / float(src_h), float(tgt) / float(src_w))
    content_h = max(1, min(tgt, int(round(src_h * scale))))
    content_w = max(1, min(tgt, int(round(src_w * scale))))

    pad_h = max(0, tgt - content_h)
    pad_w = max(0, tgt - content_w)
    align_key = str(align).strip().lower()
    if align_key in {"center", "centre"}:
        pad_top = pad_h // 2
        pad_left = pad_w // 2
    elif align_key in {"top_left", "topleft"}:
        pad_top = 0
        pad_left = 0
    else:
        raise ValueError(f"Unsupported letterbox align: {align}")

    return LetterboxState(
        original_hw=(src_h, src_w),
        content_hw=(content_h, content_w),
        canvas_hw=(tgt, tgt),
        pad_top=int(pad_top),
        pad_left=int(pad_left),
        scale=float(scale),
        pad_fill=0.0,
    )


def _to_batched_tensor(x) -> tuple["torch.Tensor", str, bool]:
    if torch is None:
        raise RuntimeError("torch is required for letterbox transforms")
    is_numpy = isinstance(x, np.ndarray)
    if is_numpy:
        tx = torch.from_numpy(np.ascontiguousarray(x))
    elif isinstance(x, torch.Tensor):
        tx = x
    else:
        raise TypeError(f"Unsupported tensor type: {type(x)}")
    if tx.ndim == 2:
        return tx.unsqueeze(0).unsqueeze(0), "hw", is_numpy
    if tx.ndim == 3:
        return tx.unsqueeze(0), "chw", is_numpy
    if tx.ndim == 4:
        return tx, "bchw", is_numpy
    raise ValueError(f"Expected 2/3/4D tensor, got shape={tuple(tx.shape)}")


def _from_batched_tensor(x: "torch.Tensor", layout: str, *, as_numpy: bool, ref_dtype: Any):
    if layout == "hw":
        out = x[0, 0]
    elif layout == "chw":
        out = x[0]
    elif layout == "bchw":
        out = x
    else:
        raise ValueError(f"Unknown layout: {layout}")
    if as_numpy:
        arr = out.detach().cpu().numpy()
        return arr.astype(ref_dtype, copy=False)
    return out.to(dtype=ref_dtype)


def apply_letterbox_chw(
    tensor,
    state: LetterboxState,
    *,
    is_mask: bool,
    pad_value: str | float = "min",
):
    batched, layout, as_numpy = _to_batched_tensor(tensor)
    ref_dtype = batched.dtype
    if is_mask:
        work = batched.float()
        mode = "nearest"
        pad_fill = 0.0
    else:
        work = batched if batched.dtype.is_floating_point else batched.float()
        mode = "bilinear"
        if isinstance(pad_value, str):
            if pad_value.strip().lower() != "min":
                raise ValueError(f"Unsupported letterbox pad_value string: {pad_value}")
            pad_fill = float(work.amin().item())
        else:
            pad_fill = float(pad_value)

    content_h, content_w = state.content_hw
    if tuple(work.shape[-2:]) != (content_h, content_w):
        if mode == "nearest":
            resized = F.interpolate(work, size=(content_h, content_w), mode="nearest")
        else:
            resized = F.interpolate(work, size=(content_h, content_w), mode="bilinear", align_corners=False)
    else:
        resized = work

    top = int(state.pad_top)
    left = int(state.pad_left)
    canvas_h, canvas_w = state.canvas_hw
    bottom = max(0, int(canvas_h) - int(content_h) - top)
    right = max(0, int(canvas_w) - int(content_w) - left)
    padded = F.pad(resized, (left, right, top, bottom), mode="constant", value=float(pad_fill))

    state.pad_fill = 0.0 if is_mask else float(pad_fill)
    if is_mask:
        padded = padded.round().to(dtype=ref_dtype)
    else:
        padded = padded.to(dtype=ref_dtype)
    return _from_batched_tensor(padded, layout, as_numpy=as_numpy, ref_dtype=ref_dtype if not as_numpy else tensor.dtype)


def invert_letterbox_hw(map2d, state: LetterboxState, *, mode: str = "bilinear"):
    batched, layout, as_numpy = _to_batched_tensor(map2d)
    ref_dtype = batched.dtype
    work = batched if batched.dtype.is_floating_point else batched.float()

    top = int(state.pad_top)
    left = int(state.pad_left)
    content_h, content_w = state.content_hw
    cropped = work[..., top : top + content_h, left : left + content_w]

    orig_h, orig_w = state.original_hw
    if tuple(cropped.shape[-2:]) != (orig_h, orig_w):
        if mode == "nearest":
            restored = F.interpolate(cropped, size=(orig_h, orig_w), mode="nearest")
        elif mode == "bilinear":
            restored = F.interpolate(cropped, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        else:
            raise ValueError(f"Unsupported inverse mode: {mode}")
    else:
        restored = cropped

    if mode == "nearest":
        restored = restored.round().to(dtype=ref_dtype)
    else:
        restored = restored.to(dtype=ref_dtype if ref_dtype.is_floating_point else torch.float32)
    return _from_batched_tensor(
        restored,
        layout,
        as_numpy=as_numpy,
        ref_dtype=(map2d.dtype if as_numpy else restored.dtype),
    )
