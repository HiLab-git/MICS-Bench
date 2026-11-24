import numpy as np


def _to_rgb_uint8(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        arr = arr[..., :3]
        if arr.dtype == np.uint8:
            return arr
        arr = arr.astype(np.float32)
        if arr.size and float(np.nanmax(arr)) <= 1.0 and float(np.nanmin(arr)) >= 0.0:
            return (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
        return np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim > 2:
        arr = arr[..., 0]
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        lo, hi = float(np.nanpercentile(arr, 1)), float(np.nanpercentile(arr, 99))
        if hi <= lo:
            lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        arr = np.zeros_like(arr) if hi <= lo else np.clip((arr - lo) / (hi - lo), 0, 1) * 255
    gray = arr.astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    rgb = _to_rgb_uint8(image).astype(np.float32)
    fg = np.asarray(mask) > 0
    rgb[fg] = (1.0 - alpha) * rgb[fg] + alpha * np.asarray(color, dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _colormap_rgb(values: np.ndarray, name: str) -> np.ndarray:
    from matplotlib import colormaps

    return np.asarray(colormaps.get_cmap(name)(np.clip(values, 0, 1))[..., :3], dtype=np.float32)


def overlay_attention(image: np.ndarray, simmap: np.ndarray, cmap: str, alpha: float) -> np.ndarray:
    rgb = _to_rgb_uint8(image).astype(np.float32) / 255.0
    sim = np.asarray(simmap, dtype=np.float32)
    finite = np.isfinite(sim)
    if not finite.any():
        norm = np.zeros_like(sim, dtype=np.float32)
    else:
        lo, hi = float(sim[finite].min()), float(sim[finite].max())
        norm = np.zeros_like(sim, dtype=np.float32)
        if hi > lo:
            norm[finite] = (sim[finite] - lo) / (hi - lo)
    heat = _colormap_rgb(norm, cmap)
    return (np.clip((1.0 - alpha) * rgb + alpha * heat, 0, 1) * 255).astype(np.uint8)
