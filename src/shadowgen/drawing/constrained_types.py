"""Specs for v2 composite-constrained sampling (all values come from config).

The final picture may only be ``paper x shadow + black ink`` (plus the object stand-in). The
constraint projects decoded predictions onto that set during sampling; see
``drawing.constraint`` (projection), ``drawing.constrained_loop`` (sampler) and
``drawing.assemble`` (final automatic assembly).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from shadowgen.drawing.types import ResampleSpec


@dataclass(frozen=True)
class InkSpec:
    """Ink strength a = 1 - smoothstep(center - s/2, center + s/2, luminance); s is the softness,
    interpolated linearly from ``softness_start`` (progress 0) to ``softness_end`` (progress 1)."""
    center: float
    softness_start: float
    softness_end: float


@dataclass(frozen=True)
class PaletteSpec:
    paper: float                            # paper luminance
    shadow: float                           # luminance of paper under the shadow
    object_rgb: tuple[float, float, float]  # flat object stand-in (distinct from the shadow)


@dataclass(frozen=True)
class BaseSpec:
    """Image the sampler starts from (SDEdit) and is told about."""
    kind: str                # "fill" | "fill_outline"
    outline_px: float        # outline width for fill_outline
    outline_value: float     # outline luminance for fill_outline


@dataclass(frozen=True)
class ProjectionSpec:
    """x0' = lerp(x0_pred, project(x0_pred), w); active for start_frac <= progress < stop_frac,
    w linear from w_start to w_end over that window."""
    start_frac: float
    stop_frac: float
    w_start: float
    w_end: float


@dataclass(frozen=True)
class BlendSpec:
    """Latent blending of the base over the shadow+object region while progress < until_frac."""
    until_frac: float
    latent_mask_threshold: float


@dataclass(frozen=True)
class FarInkSpec:
    """Ink allowance on the paper: full within near_frac x H of the shadow, zero beyond far_frac x H."""
    near_frac: float
    far_frac: float
    grid_px: int      # distance computed on this grid
    steps: int        # rungs of the dilation ladder


@dataclass(frozen=True)
class ConstrainedMethodSpec:
    base: BaseSpec
    init_strength: Optional[float]   # SDEdit start strength (None: pure noise)
    projection: Optional[ProjectionSpec]
    blend: Optional[BlendSpec]
    resample: ResampleSpec
    edge_band_px: float              # final assembly: ink removed within this band of the shadow
                                     # boundary (0 = keep all ink)
    far_ink: Optional[FarInkSpec] = None   # Arm T: suppress ink far from the shadow (None = off)
