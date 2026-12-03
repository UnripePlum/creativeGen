"""Parse the v2 sections of an experiment mapping into typed specs (every value from the YAML)."""
from __future__ import annotations

from typing import Any, Mapping, Optional

from shadowgen.drawing.constrained_types import (
    BaseSpec, BlendSpec, ConstrainedMethodSpec, FarInkSpec, InkSpec, PaletteSpec, ProjectionSpec,
)
from shadowgen.drawing.types import ResampleSpec


def ink_spec(m: Mapping[str, Any]) -> InkSpec:
    return InkSpec(float(m["center"]), float(m["softness_start"]), float(m["softness_end"]))


def palette_spec(m: Mapping[str, Any]) -> PaletteSpec:
    return PaletteSpec(
        paper=float(m["paper"]), shadow=float(m["shadow"]),
        object_rgb=tuple(float(v) for v in m["object_rgb"]),  # type: ignore[arg-type]
    )


def _optional(m: Optional[Mapping[str, Any]], build):
    return None if m is None else build(m)


def method_spec(m: Mapping[str, Any], bases: Mapping[str, Any], default_resample: Mapping[str, Any]) -> ConstrainedMethodSpec:
    b = bases[m["base"]]
    rs = {**default_resample, **(m.get("resample") or {})}
    strength = m.get("init_strength")
    return ConstrainedMethodSpec(
        base=BaseSpec(kind=str(b["kind"]), outline_px=float(b["outline_px"]), outline_value=float(b["outline_value"])),
        init_strength=None if strength is None else float(strength),
        projection=_optional(m.get("projection"), lambda p: ProjectionSpec(
            float(p["start_frac"]), float(p["stop_frac"]), float(p["w_start"]), float(p["w_end"]))),
        blend=_optional(m.get("blend"), lambda p: BlendSpec(float(p["until_frac"]), float(p["latent_mask_threshold"]))),
        resample=ResampleSpec(count=int(rs["count"]), until_frac=float(rs["until_frac"])),
        edge_band_px=float(m["edge_band_px"]),
        far_ink=_optional(m.get("far_ink"), lambda p: FarInkSpec(
            float(p["near_frac"]), float(p["far_frac"]), int(p["grid_px"]), int(p["steps"]))),
    )


def method_specs(ex: Mapping[str, Any]) -> dict[str, ConstrainedMethodSpec]:
    return {name: method_spec(m, ex["bases"], ex["resample"]) for name, m in ex["methods"].items()}
