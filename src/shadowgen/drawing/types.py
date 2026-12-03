"""Interface of the partial-drawing generator.

Contract
--------
``PartialDrawingGenerator.generate(layers, request) -> DrawingResult``.
Images are float tensors in [0, 1], shape (3, H, W) (masks (1, H, W)), H = W = the generator's
resolution, on the generator's device:
  - ``lines``: the generated drawing on white paper, with the known content (shadow fill or
    contour band, and the object footprint) erased to white;
  - ``composite``: ``lines`` darkened by the shadow coverage, with the footprint painted on top;
  - ``known_image`` / ``known_mask``: what the sampler was told to keep (pixel space);
  - ``contour``: the shadow outline stroke mask (used for the drawing-space metric).
All tunables (methods, steps, colours, widths) are given to the generator at construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import torch

from shadowgen.scene.types import ShadowLayers


@dataclass(frozen=True)
class DrawingRequest:
    method: str            # name of a configured method, e.g. "blob", "contour_init"
    prompt: str            # positive prompt, already filled with the subject
    negative_prompt: str
    seed: int


@dataclass(frozen=True)
class DrawingResult:
    lines: torch.Tensor
    composite: torch.Tensor
    known_image: torch.Tensor
    known_mask: torch.Tensor
    contour: torch.Tensor
    runtime_s: float
    peak_vram_mib: Optional[float]


class PartialDrawingGenerator(Protocol):
    def generate(self, layers: ShadowLayers, request: DrawingRequest) -> DrawingResult: ...


@dataclass(frozen=True)
class KnownStyle:
    """How the known canvas is drawn (all from config)."""
    shadow_gray: float                       # paper brightness inside the shadow, 0..1
    footprint_rgb: tuple[float, float, float]
    stroke_rgb: tuple[float, float, float]
    stroke_px: float                         # contour stroke width
    band_px: float                           # blend/erase band half-margin around the stroke
    blob_erase_margin_px: float              # erase margin around the blob when cleaning lines


@dataclass(frozen=True)
class ResampleSpec:
    """RePaint time travel: after each step within the first ``until_frac`` of the schedule,
    re-noise one step back and denoise again, ``count`` times."""
    count: int
    until_frac: float


@dataclass(frozen=True)
class MethodSpec:
    known: str                       # "blob" or "contour"
    init_strength: Optional[float]   # None: start from pure noise; else SDEdit start strength
    resample: ResampleSpec


@dataclass(frozen=True)
class SamplerSpec:
    steps: int
    guidance_scale: float
    latent_mask_threshold: float     # latent cell is "known" if its mean pixel mask >= this
