from __future__ import annotations

import io
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover - optional dependency
    Image = None

try:
    import nibabel as nib
except Exception:  # pragma: no cover - optional dependency in image-only runs
    nib = None

try:
    import tifffile
except Exception:  # pragma: no cover - PIL can still handle basic TIFF
    tifffile = None


NIFTI_SUFFIXES = (".nii", ".nii.gz")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
ARRAY_SUFFIXES = (".npy",)
MAT_SUFFIXES = (".mat",)


def _read_tiff(path: Path) -> np.ndarray:
    # tifffile mmap/seek on s3mount raises EINVAL. Load the bytes first.
    payload = io.BytesIO(path.read_bytes())
    if tifffile is not None:
        return tifffile.imread(payload)
    if Image is None:
        raise ImportError("Pillow or tifffile is required to read image files")
    return np.asarray(Image.open(payload))


def _write_tiff(path: Path, array: np.ndarray) -> None:
    # Direct imwrite on the fuse mount raises EINVAL. Stage the file locally.
    fd, tmp_name = tempfile.mkstemp(prefix="mics_tif_", suffix=path.suffix or ".tif")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if tifffile is not None:
            tifffile.imwrite(tmp, array)
        elif Image is not None:
            Image.fromarray(array).save(tmp)
        else:
            raise ImportError("Pillow or tifffile is required to write TIFF files")
        path.write_bytes(tmp.read_bytes())
    finally:
        tmp.unlink(missing_ok=True)


@dataclass
class ImageRecord:
    array: np.ndarray
    path: Path
    affine: np.ndarray | None = None
    spacing: tuple[float, ...] | None = None
    header: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _suffix(path: Path) -> str:
    name = path.name.lower()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    return path.suffix.lower()


def is_nifti(path: str | Path) -> bool:
    return str(path).lower().endswith(NIFTI_SUFFIXES)


def _source_zooms_from_reference(reference: ImageRecord | None) -> tuple[float, ...] | None:
    if reference is None:
        return None
    metadata = reference.metadata or {}
    source_zooms = metadata.get("source_zooms")
    if isinstance(source_zooms, (list, tuple)) and source_zooms:
        return tuple(float(x) for x in source_zooms)
    return None


def _source_affine_from_reference(reference: ImageRecord | None) -> np.ndarray:
    if reference is not None:
        metadata = reference.metadata or {}
        source_affine = metadata.get("source_affine")
        if source_affine is not None:
            return np.asarray(source_affine, dtype=np.float64)
        if reference.affine is not None:
            return np.asarray(reference.affine, dtype=np.float64)
    return np.eye(4, dtype=np.float64)


def _ras_radiology_to_nifti_array(arr: np.ndarray, *, layout: str | None) -> np.ndarray:
    if arr.ndim == 3 and layout in {"ZYX", "zyx"}:
        return np.ascontiguousarray(np.transpose(arr[:, ::-1, ::-1], (2, 1, 0)))
    if arr.ndim == 4 and layout in {"CZYX", "czyx"}:
        return np.ascontiguousarray(np.transpose(arr[:, :, ::-1, ::-1], (3, 2, 1, 0)))
    return np.ascontiguousarray(arr)


def _nifti_to_ras_radiology_array(arr: np.ndarray, *, as_label: bool) -> np.ndarray:
    data = np.asarray(arr)
    if data.ndim == 3:
        # nib canonical spatial order is (X, Y, Z); convert to slice-first (Z, Y, X)
        out = np.transpose(data, (2, 1, 0))
        out = out[:, ::-1, ::-1]
    elif data.ndim == 4:
        # nib canonical order is (X, Y, Z, C); convert to (C, Z, Y, X)
        out = np.transpose(data, (3, 2, 1, 0))
        out = out[:, :, ::-1, ::-1]
    else:
        raise ValueError(f"Unsupported NIfTI dimension for RAS radiology conversion: {data.shape}")
    if as_label:
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.int32, copy=False)
    else:
        out = out.astype(np.float32, copy=False)
    return out


def read_nifti_ras_radiology(path: str | Path, *, as_label: bool = False) -> ImageRecord:
    p = Path(path).expanduser()
    if nib is None:
        raise ImportError("nibabel is required to read NIfTI files")
    nii = nib.load(str(p))
    nii = nib.as_closest_canonical(nii)
    arr = np.asanyarray(nii.dataobj)
    out = _nifti_to_ras_radiology_array(arr, as_label=as_label)
    zooms = tuple(float(x) for x in nii.header.get_zooms()[: arr.ndim])
    if arr.ndim == 3 and len(zooms) >= 3:
        spacing = (zooms[2], zooms[1], zooms[0])
        dim_order = "ZYX"
        source_layout = "XYZ"
        array_layout = "ZYX"
    elif arr.ndim == 4 and len(zooms) >= 4:
        spacing = (zooms[2], zooms[1], zooms[0])
        dim_order = "CZYX"
        source_layout = "XYZC"
        array_layout = "CZYX"
    else:
        spacing = tuple(reversed(zooms))
        dim_order = "UNKNOWN"
        source_layout = "UNKNOWN"
        array_layout = "UNKNOWN"
    return ImageRecord(
        array=out,
        path=p,
        affine=nii.affine,
        spacing=spacing,
        header=nii.header,
        metadata={
            "orientation": "RAS_radiology",
            "dimension_order": dim_order,
            "raw_nifti_shape": list(arr.shape),
            "canonicalized": True,
            "source_affine": np.asarray(nii.affine, dtype=np.float64).copy(),
            "source_zooms": zooms,
            "source_layout": source_layout,
            "array_layout": array_layout,
        },
    )


def read_image(path: str | Path, *, as_label: bool = False, key: str | None = None) -> ImageRecord:
    p = Path(path).expanduser()
    ext = _suffix(p)
    if ext in NIFTI_SUFFIXES:
        return read_nifti_ras_radiology(p, as_label=as_label)

    if ext in ARRAY_SUFFIXES:
        arr = np.load(p)
        if as_label:
            arr = arr.astype(np.int32, copy=False)
        return ImageRecord(array=arr, path=p)

    if ext in MAT_SUFFIXES:
        try:
            from scipy.io import loadmat
        except Exception as exc:  # pragma: no cover
            raise ImportError("scipy is required to read MATLAB .mat files") from exc
        data = loadmat(str(p))
        chosen_key = key or ("label" if as_label else "image")
        if chosen_key not in data:
            public_keys = [k for k in data if not k.startswith("__")]
            if not public_keys:
                raise ValueError(f"No image-like arrays found in {p}")
            chosen_key = public_keys[0]
        arr = np.asarray(data[chosen_key])
        if as_label:
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            arr = arr.astype(np.int32, copy=False)
        else:
            arr = arr.astype(np.float32, copy=False)
        return ImageRecord(array=arr, path=p, metadata={"mat_key": chosen_key})

    if ext in IMAGE_SUFFIXES:
        if Image is None and tifffile is None:
            raise ImportError("Pillow or tifffile is required to read image files")
        if ext in (".tif", ".tiff"):
            arr = _read_tiff(p)
        else:
            if Image is None:
                raise ImportError("Pillow is required to read non-TIFF image files")
            arr = np.asarray(Image.open(p))
        if as_label:
            arr = arr.astype(np.int32, copy=False)
        return ImageRecord(array=arr, path=p)

    raise ValueError(f"Unsupported image format: {p}")


def write_image(
    path: str | Path,
    array: np.ndarray,
    *,
    reference: ImageRecord | None = None,
    dtype: str | np.dtype | None = None,
) -> Path:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(array)
    if dtype is not None:
        arr = arr.astype(dtype)
    ext = _suffix(p)
    if ext in NIFTI_SUFFIXES:
        if nib is None:
            raise ImportError("nibabel is required to write NIfTI files")
        metadata = (reference.metadata if reference is not None else {}) or {}
        layout = metadata.get("array_layout") or metadata.get("dimension_order")
        arr_to_write = _ras_radiology_to_nifti_array(arr, layout=str(layout) if layout is not None else None)
        affine = _source_affine_from_reference(reference)
        img = nib.Nifti1Image(arr_to_write, affine)
        img.set_qform(affine, code=1)
        img.set_sform(affine, code=1)

        source_zooms = _source_zooms_from_reference(reference)
        zooms_to_write: tuple[float, ...] | None = None
        if arr_to_write.ndim == 3:
            if source_zooms is not None and len(source_zooms) >= 3:
                zooms_to_write = tuple(float(z) for z in source_zooms[:3])
            elif reference is not None and reference.spacing is not None and len(reference.spacing) >= 3:
                sz, sy, sx = (float(reference.spacing[0]), float(reference.spacing[1]), float(reference.spacing[2]))
                zooms_to_write = (sx, sy, sz)
        elif arr_to_write.ndim == 4:
            if source_zooms is not None and len(source_zooms) >= 4:
                zooms_to_write = tuple(float(z) for z in source_zooms[:4])
            elif source_zooms is not None and len(source_zooms) >= 3:
                zooms_to_write = tuple(float(z) for z in source_zooms[:3]) + (1.0,)
            elif reference is not None and reference.spacing is not None:
                spacing = tuple(float(z) for z in reference.spacing)
                if len(spacing) >= 4:
                    zooms_to_write = (spacing[3], spacing[2], spacing[1], spacing[0])
                elif len(spacing) >= 3:
                    zooms_to_write = (spacing[2], spacing[1], spacing[0], 1.0)
        if zooms_to_write is not None:
            img.header.set_zooms(zooms_to_write)
        nib.save(img, str(p))
    elif ext in ARRAY_SUFFIXES:
        np.save(p, arr)
    elif ext in (".tif", ".tiff"):
        _write_tiff(p, arr)
    elif ext in IMAGE_SUFFIXES:
        if Image is None:
            raise ImportError("Pillow is required to write image files")
        Image.fromarray(arr).save(p)
    else:
        raise ValueError(f"Unsupported output format: {p}")
    return p
