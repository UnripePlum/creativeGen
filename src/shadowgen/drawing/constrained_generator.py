"""``ConstrainedSDXLGenerator``: v2 ``PartialDrawingGenerator`` (composite-constrained sampling).

Per request: zones from the layers -> base image (SDEdit start) -> DDIM where each predicted x0
is decoded, projected onto {paper x shadow + ink, object}, re-encoded and blended back
(optionally latent blending first) -> decode -> automatic assembly into lines and composite.
When ``layers.object_rgb`` is set, that render is the object (perspective photo) instead of the
flat stand-in colour.
``generate`` satisfies the protocol; ``generate_detailed`` also returns the raw decode and ink
coverage, and accepts ``base`` (3, H, W) to replace the method's base image (Arm H: start from an
assembled composite). ``free`` (1, H, W) is the only region allowed to leave the base: the rest of
the latent is blended back to the base on every step.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping, Optional

import torch

from shadowgen.drawing import masks
from shadowgen.drawing.allowance import ink_allowance
from shadowgen.drawing.assemble import assemble
from shadowgen.drawing.base_image import build_base, shadow_edge
from shadowgen.drawing.constrained_loop import LatentBlend, constrained_sample
from shadowgen.drawing.constrained_types import BlendSpec, ConstrainedMethodSpec, InkSpec, PaletteSpec
from shadowgen.drawing.constraint import CompositeConstraint
from shadowgen.drawing.crisp_ink import CrispInkSpec
from shadowgen.drawing.sdxl import SDXLAdapter
from shadowgen.drawing.types import DrawingRequest, DrawingResult
from shadowgen.drawing.zones import Zones
from shadowgen.scene.types import ShadowLayers


@dataclass(frozen=True)
class ConstrainedResult:
    drawing: DrawingResult
    raw: torch.Tensor        # final decode before assembly (3, H, W)
    ink_in_shadow: float
    ink_on_paper: float


class ConstrainedSDXLGenerator:
    def __init__(
        self,
        sdxl: SDXLAdapter,
        methods: Mapping[str, ConstrainedMethodSpec],
        steps: int,
        guidance_scale: float,
        palette: PaletteSpec,
        ink: InkSpec,
        contour_px: float,
        crisp: Optional[CrispInkSpec] = None,
    ):
        self.sdxl, self.methods = sdxl, methods
        self.steps, self.guidance_scale = steps, guidance_scale
        self.palette, self.ink, self.contour_px, self.crisp = palette, ink, contour_px, crisp

    def generate(self, layers: ShadowLayers, request: DrawingRequest) -> DrawingResult:
        return self.generate_detailed(layers, request).drawing

    def generate_detailed(
        self, layers: ShadowLayers, request: DrawingRequest, base: Optional[torch.Tensor] = None,
        free: Optional[torch.Tensor] = None,
    ) -> ConstrainedResult:
        if layers.canvas.size_px != self.sdxl.resolution:
            raise ValueError(f"canvas {layers.canvas.size_px}px != resolution {self.sdxl.resolution}px")
        method = self.methods[request.method]
        dev = self.sdxl.device
        cuda = torch.device(dev).type == "cuda"
        if cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()

        zones = Zones.from_layers(
            ShadowLayers(layers.canvas, layers.light, layers.shadow.to(dev), layers.footprint.to(dev))
        )
        object_image = None if layers.object_rgb is None else layers.object_rgb.to(dev)
        allow = None if method.far_ink is None else ink_allowance(zones, method.far_ink)
        constraint = CompositeConstraint(zones, self.palette, self.ink, allow, object_image)
        base = build_base(method.base, zones, self.palette, object_image) if base is None else base.to(dev)
        z_base = self.sdxl.encode(base)

        def projector(z: torch.Tensor, progress: float) -> torch.Tensor:
            return self.sdxl.encode(constraint.project(self.sdxl.decode(z), progress))

        blend: Optional[LatentBlend] = None
        if free is not None:
            hold = (1 - free.to(dev)).clamp(0, 1)
            blend = LatentBlend(BlendSpec(1.0, 0.25), masks.to_latent(hold, self.sdxl.latent_factor, 0.25))
        elif method.blend is not None:
            m = masks.to_latent(zones.cast, self.sdxl.latent_factor, method.blend.latent_mask_threshold)
            blend = LatentBlend(method.blend, m)
        cond = self.sdxl.text(request.prompt, request.negative_prompt)
        gen = torch.Generator(device=dev).manual_seed(request.seed)
        z0 = constrained_sample(
            self.sdxl.eps_fn(cond, self.guidance_scale), self.sdxl.scheduler(), z_base, self.steps,
            method.init_strength, gen, projector, method.projection, blend, method.resample,
        )
        raw = self.sdxl.decode(z0)
        asm = assemble(raw, zones, self.palette, self.ink, method.edge_band_px, allow, self.crisp, object_image)

        peak: Optional[float] = None
        if cuda:
            torch.cuda.synchronize(dev)
            peak = torch.cuda.max_memory_allocated(dev) / 2**20
        drawing = DrawingResult(
            lines=asm.lines, composite=asm.composite, known_image=base, known_mask=zones.cast,
            contour=shadow_edge(zones, self.contour_px), runtime_s=time.perf_counter() - t0,
            peak_vram_mib=peak,
        )
        return ConstrainedResult(drawing, raw, asm.ink_in_shadow, asm.ink_on_paper)
