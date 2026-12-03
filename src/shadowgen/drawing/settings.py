"""Parse the drawing sections of an experiment mapping into typed specs (no defaults here:
every value comes from the YAML)."""
from __future__ import annotations

from typing import Any, Mapping

from shadowgen.drawing.types import KnownStyle, MethodSpec, ResampleSpec, SamplerSpec


def known_style(m: Mapping[str, Any]) -> KnownStyle:
    return KnownStyle(
        shadow_gray=float(m["shadow_gray"]),
        footprint_rgb=tuple(float(v) for v in m["footprint_rgb"]),  # type: ignore[arg-type]
        stroke_rgb=tuple(float(v) for v in m["stroke_rgb"]),  # type: ignore[arg-type]
        stroke_px=float(m["stroke_px"]),
        band_px=float(m["band_px"]),
        blob_erase_margin_px=float(m["blob_erase_margin_px"]),
    )


def sampler_spec(m: Mapping[str, Any]) -> SamplerSpec:
    return SamplerSpec(
        steps=int(m["steps"]),
        guidance_scale=float(m["guidance_scale"]),
        latent_mask_threshold=float(m["latent_mask_threshold"]),
    )


def method_specs(methods: Mapping[str, Any], default_resample: Mapping[str, Any]) -> dict[str, MethodSpec]:
    out = {}
    for name, m in methods.items():
        rs = {**default_resample, **(m.get("resample") or {})}
        strength = m.get("init_strength")
        out[name] = MethodSpec(
            known=str(m["known"]),
            init_strength=None if strength is None else float(strength),
            resample=ResampleSpec(count=int(rs["count"]), until_frac=float(rs["until_frac"])),
        )
    return out
