from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage


def _to_numpy_binary(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return (np.asarray(x) > 0).astype(np.uint8)


def _normalize_spacing(spacing, ndim: int) -> tuple[float, ...]:
    if spacing is None:
        return tuple(1.0 for _ in range(ndim))
    spacing_arr = tuple(float(x) for x in spacing)
    if len(spacing_arr) < ndim:
        spacing_arr = spacing_arr + tuple(1.0 for _ in range(ndim - len(spacing_arr)))
    return spacing_arr[:ndim]


def _edge_points(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        structure = ndimage.generate_binary_structure(2, 1)
    elif mask.ndim == 3:
        structure = ndimage.generate_binary_structure(3, 1)
    else:
        raise ValueError(f"Unsupported mask ndim for surface metrics: {mask.ndim}")
    eroded = ndimage.binary_erosion(mask, structure)
    return np.asarray(mask, np.uint8) - np.asarray(eroded, np.uint8)


def _binary_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = float((pred & gt).sum())
    return float((2.0 * inter + 1e-5) / (float(pred.sum() + gt.sum()) + 1e-5))


def _binary_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = float((pred & gt).sum())
    union = float((pred | gt).sum())
    return float((inter + 1e-5) / (union + 1e-5))


def _binary_hd95(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, ...]) -> float:
    pred_edge = _edge_points(pred)
    gt_edge = _edge_points(gt)
    n_pred = int(pred_edge.sum())
    n_gt = int(gt_edge.sum())
    if n_pred + n_gt == 0:
        return 0.0
    if n_pred == 0 or n_gt == 0:
        return 100.0
    pred_dist = ndimage.distance_transform_edt(1 - pred_edge, sampling=spacing)
    gt_dist = ndimage.distance_transform_edt(1 - gt_edge, sampling=spacing)
    d1 = np.sort(pred_dist[gt_edge > 0])
    d2 = np.sort(gt_dist[pred_edge > 0])
    p1 = d1[int(len(d1) * 0.95)]
    p2 = d2[int(len(d2) * 0.95)]
    return float(max(p1, p2))


def _binary_assd(pred: np.ndarray, gt: np.ndarray, spacing: tuple[float, ...]) -> float:
    pred_edge = _edge_points(pred)
    gt_edge = _edge_points(gt)
    n_pred = int(pred_edge.sum())
    n_gt = int(gt_edge.sum())
    if n_pred + n_gt == 0:
        return 0.0
    if n_pred == 0 or n_gt == 0:
        return 20.0
    pred_dist = ndimage.distance_transform_edt(1 - pred_edge, sampling=spacing)
    gt_dist = ndimage.distance_transform_edt(1 - gt_edge, sampling=spacing)
    return float(((pred_dist * gt_edge).sum() + (gt_dist * pred_edge).sum()) / float(n_pred + n_gt))


def calculate_seg_metrics(
    pred,
    gt,
    spacing=None,
    metrics: list[str] | None = None,
) -> dict[str, float]:
    """Compute selected binary segmentation metrics with simple outlier clipping."""
    metric_names = [str(m).lower() for m in (metrics or ["dice", "assd", "hd95"])]
    pred = _to_numpy_binary(pred)
    gt = _to_numpy_binary(gt)
    if pred.ndim != gt.ndim:
        raise ValueError(f"pred/gt ndim mismatch: {pred.ndim} vs {gt.ndim}")
    spacing_t = _normalize_spacing(spacing, pred.ndim)

    out: dict[str, float] = {}
    if "dice" in metric_names:
        out["dice"] = _binary_dice(pred, gt)
    if "iou" in metric_names:
        out["iou"] = _binary_iou(pred, gt)
    if "hd95" in metric_names:
        score = _binary_hd95(pred, gt, spacing_t)
        # score = min(score, 50.0)  # to reject outliers
        out["hd95"] = float(score)
    if "assd" in metric_names:
        score = _binary_assd(pred, gt, spacing_t)
        # score = min(score, 20.0)  # to reject outliers
        out["assd"] = float(score)
    return out

