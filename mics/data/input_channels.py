from __future__ import annotations

from typing import Any

import numpy as np


def resolve_input_channel_metadata(
    protocol: dict[str, Any] | None,
    schema: Any | None,
) -> dict[str, Any] | None:
    """Resolve optional pseudo-RGB channel selection.

    Priority:
    1. protocol.input_channels.indices
    2. schema.image_channels.pseudo_rgb.indices
    3. None -> caller keeps legacy behavior
    """
    protocol = protocol or {}
    indices: list[int] | None = None
    names: list[str] = []
    source: str | None = None

    input_channels = protocol.get("input_channels")
    if isinstance(input_channels, dict) and input_channels.get("indices") is not None:
        indices = [int(x) for x in input_channels["indices"]]
        names = [str(x) for x in (input_channels.get("names") or [])]
        source = "protocol.input_channels"
    elif schema is not None:
        image_channels = getattr(schema, "image_channels", None) or {}
        pseudo = image_channels.get("pseudo_rgb") if isinstance(image_channels, dict) else None
        if isinstance(pseudo, dict) and pseudo.get("indices") is not None:
            indices = [int(x) for x in pseudo["indices"]]
            names = [str(x) for x in (pseudo.get("names") or [])]
            source = "schema.image_channels.pseudo_rgb"

    if indices is None:
        return None

    _validate_channel_indices(indices, names)
    return {"indices": indices, "names": names, "source": source}


def _validate_channel_indices(indices: list[int], names: list[str]) -> None:
    if len(indices) != 3:
        raise ValueError(f"pseudo-RGB channel selection requires exactly 3 indices, got {indices}")
    if any(i < 0 for i in indices):
        raise ValueError(f"channel indices must be non-negative, got {indices}")
    if names and len(names) != len(indices):
        raise ValueError(
            f"channel names length {len(names)} does not match indices length {len(indices)}"
        )


def extract_canonical_slice(
    array: np.ndarray,
    slice_idx: int | None,
    channel_indices: list[int] | None = None,
) -> np.ndarray:
    if slice_idx is None or array.ndim < 3:
        if channel_indices is not None and array.ndim == 4:
            max_idx = array.shape[0] - 1
            if any(i > max_idx for i in channel_indices):
                raise ValueError(
                    f"channel_indices {channel_indices} out of bounds for C={array.shape[0]}"
                )
            return array[channel_indices, ...]
        return array

    z = int(slice_idx)
    if array.ndim == 3:
        # Keep HWC RGB as-is for 2D datasets.
        if array.shape[-1] in (1, 3, 4) and array.shape[0] > 8 and array.shape[1] > 8:
            return array
        z = max(0, min(z, array.shape[0] - 1))
        return array[z, ...]

    if array.ndim == 4:
        # Canonical volume image order is CZYX when channel axis is leading and small.
        if array.shape[0] <= 8 and array.shape[1] > array.shape[0]:
            z = max(0, min(z, array.shape[1] - 1))
            sliced = array[:, z, ...]
            if channel_indices is not None:
                max_idx = array.shape[0] - 1
                if any(i > max_idx for i in channel_indices):
                    raise ValueError(
                        f"channel_indices {channel_indices} out of bounds for C={array.shape[0]}"
                    )
                return sliced[channel_indices, ...]
            return sliced
        # Backward-compatible fallback for legacy XY ZC.
        if array.shape[-1] <= 8 and array.shape[0] > 8 and array.shape[1] > 8:
            z = max(0, min(z, array.shape[2] - 1))
            sliced = array[:, :, z, :]
            if channel_indices is not None:
                if sliced.ndim == 3 and sliced.shape[-1] > sliced.shape[0]:
                    max_idx = sliced.shape[-1] - 1
                    if any(i > max_idx for i in channel_indices):
                        raise ValueError(
                            f"channel_indices {channel_indices} out of bounds for C={sliced.shape[-1]}"
                        )
                    return sliced[..., channel_indices]
                max_idx = sliced.shape[0] - 1
                if any(i > max_idx for i in channel_indices):
                    raise ValueError(
                        f"channel_indices {channel_indices} out of bounds for C={sliced.shape[0]}"
                    )
                return sliced[channel_indices, ...]
            return sliced

    z = max(0, min(z, array.shape[-1] - 1))
    return array[..., z]
