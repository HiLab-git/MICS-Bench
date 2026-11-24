from __future__ import annotations

from typing import Any

from mics.transforms.tta_transforms import (
    GammaTransform,
    GaussianBlurTransform,
    IdentityTransform,
    ScaleTransform,
    TTATransform,
    TranslationTransform,
)


def normalize_tta_cfg(tta_cfg: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(tta_cfg or {})
    cfg.setdefault("enabled", False)
    transforms = cfg.get("transforms") or ["identity"]
    cfg["transforms"] = list(transforms)
    merge = cfg.get("merge") if isinstance(cfg.get("merge"), dict) else {}
    cfg["merge"] = {
        "type": str(merge.get("type", "probability_mean")),
        "threshold": float(merge.get("threshold", 0.5)),
    }
    cfg["mode"] = str(cfg.get("mode", "query_only"))
    return cfg


def parse_tta_transform(spec: Any) -> TTATransform:
    if isinstance(spec, TTATransform):
        return spec
    if isinstance(spec, str):
        name = spec.strip().lower()
        if name in {"identity", "baseline"}:
            return IdentityTransform()
        raise ValueError(
            f"Unsupported string TTA transform '{spec}'. "
            "Allowed string: 'identity'. Use dict spec for scale/translation."
        )
    if isinstance(spec, dict):
        t_type = str(spec.get("type", "")).strip().lower()
        if t_type == "identity":
            return IdentityTransform()
        if t_type == "scale":
            return ScaleTransform(
                scale=float(spec["scale"]),
                keep_canvas_size=bool(spec.get("keep_canvas_size", True)),
            )
        if t_type == "translation":
            return TranslationTransform(
                dx_ratio=float(spec["dx_ratio"]),
                dy_ratio=float(spec["dy_ratio"]),
                keep_canvas_size=bool(spec.get("keep_canvas_size", True)),
                padding_mode=str(spec.get("padding_mode", "constant")),
            )
        if t_type == "gamma":
            return GammaTransform(gamma=float(spec["gamma"]))
        if t_type == "gaussian_blur":
            return GaussianBlurTransform(
                sigma=float(spec["sigma"]),
                truncate=float(spec.get("truncate", 3.0)),
            )
    raise ValueError(
        f"Unsupported TTA transform spec: {spec}. "
        "Supported: identity, scale, translation, gamma, gaussian_blur."
    )


def resolve_tta_settings(tta_runtime: dict[str, Any]) -> list[dict[str, Any]]:
    enabled = bool(tta_runtime.get("enabled", False))
    mode = str(tta_runtime.get("mode", "query_only")).strip().lower()
    if not enabled:
        return [
            {
                "name": "baseline",
                "query_transform": IdentityTransform(),
                "support_transform": IdentityTransform(),
            }
        ]

    raw_settings = tta_runtime.get("settings")
    settings: list[dict[str, Any]] = []
    if isinstance(raw_settings, list) and raw_settings:
        if len(raw_settings) != 1:
            raise ValueError("TTA config must define exactly one setting; split compound TTA into separate config files.")
        for i, item in enumerate(raw_settings):
            if not isinstance(item, dict):
                raise ValueError(f"tta.settings[{i}] must be an object")
            settings.append(
                {
                    "name": str(item.get("name", f"setting_{i}")),
                    "query_transform": parse_tta_transform(item.get("query_transform", {"type": "identity"})),
                    "support_transform": parse_tta_transform(item.get("support_transform", {"type": "identity"})),
                }
            )
    else:
        transforms = list(tta_runtime.get("transforms") or ["identity"])
        if len(transforms) != 1:
            raise ValueError("TTA config must define exactly one transform; split compound TTA into separate config files.")
        for i, spec in enumerate(transforms):
            t_obj = parse_tta_transform(spec)
            settings.append(
                {
                    "name": f"query_{t_obj.name}_{i}",
                    "query_transform": t_obj,
                    "support_transform": IdentityTransform(),
                }
            )

    if mode not in {"query_only", "support_only", "query_support"}:
        raise ValueError(f"Unsupported tta mode: {mode}")
    for row in settings:
        if mode == "query_only":
            row["support_transform"] = IdentityTransform()
        elif mode == "support_only":
            row["query_transform"] = IdentityTransform()
    return settings

