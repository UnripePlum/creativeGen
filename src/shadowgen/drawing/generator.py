"""``BlendedSDXLGenerator``: the training-free ``PartialDrawingGenerator``.

Per request: build the known canvas for the method's kind, encode it, run the blended DDIM loop
(optionally SDEdit start and RePaint resampling), decode, erase the known band to get ``lines``
and composite the shadow and footprint back automatically.
"""
from __future__ import annotations

import time
from typing import Mapping, Optional

import torch

from shadowgen.drawing import compose, masks
from shadowgen.drawing.blended_loop import blended_sample
from shadowgen.drawing.known import build_known
from shadowgen.drawing.sdxl import SDXLAdapter
from shadowgen.drawing.types import (
    DrawingRequest, DrawingResult, KnownStyle, MethodSpec, SamplerSpec,
)
from shadowgen.scene.types import ShadowLayers


def _layers_to(layers: ShadowLayers, device) -> ShadowLayers:
    return ShadowLayers(
        canvas=layers.canvas, light=layers.light,
        shadow=layers.shadow.to(device), footprint=layers.footprint.to(device),
        object_rgb=None if layers.object_rgb is None else layers.object_rgb.to(device),
    )


class BlendedSDXLGenerator:
    def __init__(
        self,
        sdxl: SDXLAdapter,
        methods: Mapping[str, MethodSpec],
        sampler: SamplerSpec,
        style: KnownStyle,
    ):
        self.sdxl, self.methods, self.sampler, self.style = sdxl, methods, sampler, style

    def generate(self, layers: ShadowLayers, request: DrawingRequest) -> DrawingResult:
        if layers.canvas.size_px != self.sdxl.resolution:
            raise ValueError(
                f"canvas {layers.canvas.size_px}px != generator resolution {self.sdxl.resolution}px"
            )
        method = self.methods[request.method]
        dev = self.sdxl.device
        cuda = torch.device(dev).type == "cuda"
        if cuda:
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()

        layers = _layers_to(layers, dev)
        known = build_known(method.known, layers, self.style)
        z_known = self.sdxl.encode(known.image)
        m = masks.to_latent(known.blend_mask, self.sdxl.latent_factor, self.sampler.latent_mask_threshold)
        cond = self.sdxl.text(request.prompt, request.negative_prompt)
        gen = torch.Generator(device=dev).manual_seed(request.seed)
        z0 = blended_sample(
            self.sdxl.eps_fn(cond, self.sampler.guidance_scale), self.sdxl.scheduler(), z_known, m,
            self.sampler.steps, method.init_strength, method.resample, gen,
        )
        decoded = self.sdxl.decode(z0)
        lines = compose.erase(decoded, known.erase_mask)
        comp = compose.composite(
            lines, layers.shadow, layers.footprint, self.style.shadow_gray,
            self.style.footprint_rgb, layers.object_rgb,
        )

        peak: Optional[float] = None
        if cuda:
            torch.cuda.synchronize(dev)
            peak = torch.cuda.max_memory_allocated(dev) / 2**20
        return DrawingResult(
            lines=lines, composite=comp, known_image=known.image, known_mask=known.blend_mask,
            contour=known.contour, runtime_s=time.perf_counter() - t0, peak_vram_mib=peak,
        )
