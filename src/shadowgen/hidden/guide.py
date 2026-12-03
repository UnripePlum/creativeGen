"""Hidden-image illusion: the low frequencies of a generated picture follow a team-made pattern.

Seen up close the picture is the prompt (a village, a forest); squinting or shrunk, its coarse
light/dark layout is the pattern (a spiral, a word). Training-free, after the low-pass/high-pass
factorisation of Factorized Diffusion (Geng, Park, Owens, ECCV 2024), re-implemented for a latent
model: at each sampling step the predicted clean image is decoded, its blurred luminance is pulled
towards the blurred pattern, and it is encoded back (``hidden.sampler``).

Contract
--------
``PatternSpec(kind, ...)`` and ``make_pattern(spec, size) -> (1, H, W)`` in [0, 1] (1 = light):
kinds ``spiral`` (``arms``, ``twist``), ``checker`` (``cells``), ``text`` (``text``, ``height_frac``,
optional ``bold`` = stroke width / font size, ``max_line_chars``: longer texts go on two lines via
``wrap_text``; optional ``height_frac_two_lines`` used instead of ``height_frac`` when wrapped),
``rings`` (``rings``). Drawn by code: the "simple
mask" input the rules allow.
``lowpass(x, sigma_px) -> x`` separable Gaussian blur (reflect padding), any (C, H, W).
``GuideSpec(sigma_frac, dark, light, strength, keep_mean=0)``; ``pull_low(img, pattern, spec) -> img``
moves the blurred luminance of ``img`` (3, H, W) a ``strength`` share of the way to the blurred
pattern mapped to [dark, light] (with ``keep_mean`` = 1, shifted to the picture's own mean so only
the contrast is imposed), adding the same offset to R, G and B (colour and detail kept), or with
``multiply`` = 1 scaling R, G and B by the same gain (texture kept in darkened parts).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

MIN_LUM = 0.02   # floor on the blurred luminance when scaling brightness (avoids dividing by ~0)


@dataclass(frozen=True)
class GuideSpec:
    sigma_frac: float     # blur sigma / image side
    dark: float           # luminance the pattern's dark parts are pulled to
    light: float
    strength: float       # 0 = no pull, 1 = blurred luminance replaced
    keep_mean: float = 0.0  # 1 = shift the target to the picture's own mean brightness (only contrast is imposed)
    multiply: float = 0.0   # 1 = reach the target by scaling brightness (keeps texture in dark parts), 0 = adding

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "GuideSpec":
        return cls(**{k: float(m[k]) for k in cls.__dataclass_fields__ if k in m})


def _coords(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    t = (torch.arange(size, dtype=torch.float32) + 0.5) / size * 2 - 1
    yy, xx = torch.meshgrid(t, t, indexing="ij")
    return xx, yy


def make_pattern(spec: Mapping[str, Any], size: int) -> torch.Tensor:
    kind = spec["kind"]
    xx, yy = _coords(size)
    if kind == "spiral":
        r, a = (xx ** 2 + yy ** 2).sqrt(), torch.atan2(yy, xx)
        v = torch.sin(int(spec["arms"]) * a + float(spec["twist"]) * 2 * math.pi * r)
        return (v > 0).float()[None]
    if kind == "checker":
        n = int(spec["cells"])
        cx, cy = ((xx + 1) / 2 * n).floor(), ((yy + 1) / 2 * n).floor()
        return ((cx + cy) % 2).float()[None]
    if kind == "rings":
        r = (xx ** 2 + yy ** 2).sqrt()
        return (torch.sin(float(spec["rings"]) * math.pi * r) > 0).float()[None]
    if kind == "text":
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("L", (size, size), 255)
        d = ImageDraw.Draw(img)
        text = wrap_text(str(spec["text"]), int(spec.get("max_line_chars", 0)))
        frac = spec["height_frac_two_lines"] if "\n" in text and "height_frac_two_lines" in spec else spec["height_frac"]
        px = int(size * float(frac))
        bold = float(spec.get("bold", 0.0))              # stroke width / font size: thicker letters
        font, sw = ImageFont.load_default(size=px), int(px * bold)
        box = d.textbbox((0, 0), text, font=font, stroke_width=sw)
        w, h = box[2] - box[0], box[3] - box[1]
        if w > 0.92 * size:                              # shrink long words to fit the width
            px = int(px * 0.92 * size / w)
            font, sw = ImageFont.load_default(size=px), int(px * bold)
            box = d.textbbox((0, 0), text, font=font, stroke_width=sw)
            w, h = box[2] - box[0], box[3] - box[1]
        d.text(((size - w) / 2 - box[0], (size - h) / 2 - box[1]), text, fill=0, font=font,
               stroke_width=sw, stroke_fill=0, align="center")
        return torch.from_numpy(__import__("numpy").asarray(img, dtype="float32") / 255.0)[None]
    raise ValueError(f"unknown pattern kind {kind!r}")


def wrap_text(text: str, max_line_chars: int) -> str:
    """Split a long text into two lines (at the space nearest the middle, else in the middle)."""
    if max_line_chars <= 0 or len(text) <= max_line_chars or "\n" in text:
        return text
    mid = len(text) // 2
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if spaces:
        i = min(spaces, key=lambda k: abs(k - mid))
        return text[:i] + "\n" + text[i + 1:]
    return text[:mid] + "\n" + text[mid:]


def lowpass(x: torch.Tensor, sigma_px: float) -> torch.Tensor:
    if sigma_px <= 0:
        return x
    r = int(math.ceil(3 * sigma_px))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma_px) ** 2)
    k = (k / k.sum())
    c = x.shape[0]
    y = F.conv2d(F.pad(x[None], (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)[0]


def pull_low(img: torch.Tensor, pattern: torch.Tensor, spec: GuideSpec) -> torch.Tensor:
    sigma = spec.sigma_frac * img.shape[-1]
    lum = img.mean(0, keepdim=True)
    target = lowpass(spec.dark + (spec.light - spec.dark) * pattern.to(img), sigma)
    low = lowpass(lum, sigma)
    target = target + spec.keep_mean * (low.mean() - target.mean())
    want = low + spec.strength * (target - low)
    if spec.multiply > 0:
        return (img * want.clamp(min=0.0) / low.clamp(min=MIN_LUM)).clamp(0, 1)
    return (img + want - low).clamp(0, 1)
