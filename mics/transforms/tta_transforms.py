from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _to_batched_tensor(x: torch.Tensor) -> tuple[torch.Tensor, str]:
    if x.ndim == 4:
        return x, "bchw"
    if x.ndim == 3:
        return x.unsqueeze(0), "chw"
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0), "hw"
    raise ValueError(f"Expected tensor with 2/3/4 dims, got shape={tuple(x.shape)}")


def _from_batched_tensor(x: torch.Tensor, original_layout: str) -> torch.Tensor:
    if original_layout == "bchw":
        return x
    if original_layout == "chw":
        return x[0]
    if original_layout == "hw":
        return x[0, 0]
    raise ValueError(f"Unknown layout: {original_layout}")


def _affine_sample(
    x: torch.Tensor,
    *,
    theta: torch.Tensor,
    mode: str,
    padding_mode: str,
) -> torch.Tensor:
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(
        x,
        grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=False,
    )


def _cast_like(transformed: torch.Tensor, ref: torch.Tensor, *, is_mask: bool) -> torch.Tensor:
    if ref.dtype == torch.bool:
        return transformed > 0.5
    if is_mask and not ref.dtype.is_floating_point:
        return transformed.round().to(dtype=ref.dtype)
    return transformed.to(dtype=ref.dtype)


class TTATransform:
    name: str = "base"

    def apply_image(self, image: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def apply_mask(self, mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def invert_prediction(self, pred: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        raise NotImplementedError


class IdentityTransform(TTATransform):
    name = "identity"

    def apply_image(self, image: torch.Tensor) -> torch.Tensor:
        return image

    def apply_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return mask

    def invert_prediction(self, pred: torch.Tensor) -> torch.Tensor:
        return pred

    def metadata(self) -> dict[str, Any]:
        return {
            "type": "identity",
            "keep_canvas_size": True,
            "image_interpolation": "bilinear",
            "mask_interpolation": "nearest",
        }


class GammaTransform(TTATransform):
    name = "gamma"

    def __init__(self, gamma: float):
        g = float(gamma)
        if g <= 0:
            raise ValueError("gamma must be > 0")
        self.gamma = g

    def apply_image(self, image: torch.Tensor) -> torch.Tensor:
        out = image.float().clamp(0, 1).pow(self.gamma)
        if torch.is_floating_point(image):
            return out.to(dtype=image.dtype)
        return out

    def apply_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return mask

    def invert_prediction(self, pred: torch.Tensor) -> torch.Tensor:
        return pred

    def metadata(self) -> dict[str, Any]:
        return {
            "type": "gamma",
            "gamma": float(self.gamma),
            "keep_canvas_size": True,
            "image_interpolation": "none",
            "mask_interpolation": "none",
        }


class GaussianBlurTransform(TTATransform):
    name = "gaussian_blur"

    def __init__(self, sigma: float, truncate: float = 3.0):
        s = float(sigma)
        if s <= 0:
            raise ValueError("sigma must be > 0")
        self.sigma = s
        self.truncate = float(truncate)

    def _kernel_1d(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        radius = max(1, int(math.ceil(self.truncate * self.sigma)))
        x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        kernel = torch.exp(-0.5 * (x / self.sigma).pow(2))
        return kernel / kernel.sum()

    def apply_image(self, image: torch.Tensor) -> torch.Tensor:
        batched, layout = _to_batched_tensor(image)
        work = batched if batched.dtype.is_floating_point else batched.float()
        kernel = self._kernel_1d(device=work.device, dtype=work.dtype)
        channels = work.shape[1]
        pad = kernel.numel() // 2
        kernel_x = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
        kernel_y = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
        out = F.conv2d(work, kernel_x, padding=(0, pad), groups=channels)
        out = F.conv2d(out, kernel_y, padding=(pad, 0), groups=channels)
        if image.dtype.is_floating_point:
            out = out.to(dtype=image.dtype)
        return _from_batched_tensor(out, layout)

    def apply_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return mask

    def invert_prediction(self, pred: torch.Tensor) -> torch.Tensor:
        return pred

    def metadata(self) -> dict[str, Any]:
        return {
            "type": "gaussian_blur",
            "sigma": float(self.sigma),
            "truncate": float(self.truncate),
            "keep_canvas_size": True,
            "image_interpolation": "gaussian_blur",
            "mask_interpolation": "none",
        }


class ScaleTransform(TTATransform):
    name = "scale"

    def __init__(self, scale: float, keep_canvas_size: bool = True):
        s = float(scale)
        if s <= 0:
            raise ValueError("scale must be > 0")
        self.scale = s
        self.keep_canvas_size = bool(keep_canvas_size)

    def _theta(self, batch_size: int, device: torch.device, dtype: torch.dtype, *, inverse: bool) -> torch.Tensor:
        factor = self.scale if inverse else 1.0 / self.scale
        theta = torch.tensor(
            [[factor, 0.0, 0.0], [0.0, factor, 0.0]],
            device=device,
            dtype=dtype,
        )
        return theta.unsqueeze(0).repeat(batch_size, 1, 1)

    def _apply(self, x: torch.Tensor, *, mode: str, inverse: bool) -> torch.Tensor:
        batched, layout = _to_batched_tensor(x)
        theta = self._theta(
            batched.shape[0],
            batched.device,
            batched.dtype if batched.dtype.is_floating_point else torch.float32,
            inverse=inverse,
        )
        work = batched if batched.dtype.is_floating_point else batched.float()
        out = _affine_sample(work, theta=theta, mode=mode, padding_mode="zeros")
        out = _cast_like(out, batched, is_mask=(mode == "nearest"))
        return _from_batched_tensor(out, layout)

    def apply_image(self, image: torch.Tensor) -> torch.Tensor:
        return self._apply(image, mode="bilinear", inverse=False)

    def apply_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return self._apply(mask, mode="nearest", inverse=False)

    def invert_prediction(self, pred: torch.Tensor) -> torch.Tensor:
        return self._apply(pred, mode="bilinear", inverse=True)

    def metadata(self) -> dict[str, Any]:
        return {
            "type": "scale",
            "scale": float(self.scale),
            "keep_canvas_size": bool(self.keep_canvas_size),
            "image_interpolation": "bilinear",
            "mask_interpolation": "nearest",
        }


class TranslationTransform(TTATransform):
    name = "translation"

    def __init__(
        self,
        dx_ratio: float,
        dy_ratio: float,
        keep_canvas_size: bool = True,
        padding_mode: str = "constant",
    ):
        self.dx_ratio = float(dx_ratio)
        self.dy_ratio = float(dy_ratio)
        self.keep_canvas_size = bool(keep_canvas_size)
        self.padding_mode = str(padding_mode)
        if self.padding_mode not in {"constant", "zeros", "border", "reflection"}:
            raise ValueError(f"Unsupported padding_mode: {self.padding_mode}")

    def _theta(self, batch_size: int, device: torch.device, dtype: torch.dtype, *, inverse: bool) -> torch.Tensor:
        # grid_sample uses output->input mapping; sign is reversed for forward shift.
        tx = 2.0 * self.dx_ratio
        ty = 2.0 * self.dy_ratio
        if not inverse:
            tx, ty = -tx, -ty
        theta = torch.tensor(
            [[1.0, 0.0, tx], [0.0, 1.0, ty]],
            device=device,
            dtype=dtype,
        )
        return theta.unsqueeze(0).repeat(batch_size, 1, 1)

    def _apply(self, x: torch.Tensor, *, mode: str, inverse: bool) -> torch.Tensor:
        batched, layout = _to_batched_tensor(x)
        theta = self._theta(
            batched.shape[0],
            batched.device,
            batched.dtype if batched.dtype.is_floating_point else torch.float32,
            inverse=inverse,
        )
        work = batched if batched.dtype.is_floating_point else batched.float()
        pad_mode = "zeros" if self.padding_mode in {"constant", "zeros"} else self.padding_mode
        out = _affine_sample(work, theta=theta, mode=mode, padding_mode=pad_mode)
        out = _cast_like(out, batched, is_mask=(mode == "nearest"))
        return _from_batched_tensor(out, layout)

    def apply_image(self, image: torch.Tensor) -> torch.Tensor:
        return self._apply(image, mode="bilinear", inverse=False)

    def apply_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return self._apply(mask, mode="nearest", inverse=False)

    def invert_prediction(self, pred: torch.Tensor) -> torch.Tensor:
        return self._apply(pred, mode="bilinear", inverse=True)

    def metadata(self) -> dict[str, Any]:
        return {
            "type": "translation",
            "dx_ratio": float(self.dx_ratio),
            "dy_ratio": float(self.dy_ratio),
            "keep_canvas_size": bool(self.keep_canvas_size),
            "padding_mode": str(self.padding_mode),
            "image_interpolation": "bilinear",
            "mask_interpolation": "nearest",
        }


def build_stability_tta_settings(
    scale_factors: tuple[float, float] = (0.9, 1.1),
    shift: tuple[float, float] = (-0.03, -0.03),
) -> list[dict[str, Any]]:
    q_shift = TranslationTransform(float(shift[0]), float(shift[1]))
    return [
        {
            "name": "baseline",
            "query_transform": IdentityTransform(),
            "support_transform": IdentityTransform(),
        },
        {
            "name": f"q_scale_{float(scale_factors[0]):g}",
            "query_transform": ScaleTransform(float(scale_factors[0])),
            "support_transform": IdentityTransform(),
        },
        {
            "name": f"q_scale_{float(scale_factors[1]):g}",
            "query_transform": ScaleTransform(float(scale_factors[1])),
            "support_transform": IdentityTransform(),
        },
        {
            "name": f"s_scale_{float(scale_factors[0]):g}",
            "query_transform": IdentityTransform(),
            "support_transform": ScaleTransform(float(scale_factors[0])),
        },
        {
            "name": f"s_scale_{float(scale_factors[1]):g}",
            "query_transform": IdentityTransform(),
            "support_transform": ScaleTransform(float(scale_factors[1])),
        },
        {
            "name": "q_shift",
            "query_transform": q_shift,
            "support_transform": IdentityTransform(),
        },
        {
            "name": "s_shift",
            "query_transform": IdentityTransform(),
            "support_transform": TranslationTransform(float(shift[0]), float(shift[1])),
        },
    ]

