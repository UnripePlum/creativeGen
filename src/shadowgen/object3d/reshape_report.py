"""Side-by-side images and an index for shadow-reshaping runs.

Contract
--------
``shadow_tile(shadow, target, paper_rgb, darkness, outline_rgb) -> uint8 (H, W, 3)``: the shadow
on paper with the target's outline drawn over it.
``target_tile(target) -> uint8 (H, W, 3)``: the target as grey on white.
``write_comparison(path, tiles, turntables)``: one PNG; row 1 = the given labelled tiles (target,
shadow before, shadow after), then one row per labelled turntable grid (e.g. before, after, and
another parameterization's after), scaled to the row width.
``write_summary_html(path, rows)``: a table of per-run metrics with each run's comparison image.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.object3d.fractal import contour


def _rgb(values: Sequence[float], device: torch.device) -> torch.Tensor:
    return torch.tensor([float(v) for v in values], device=device).view(3, 1, 1)


def _to_uint8(chw: torch.Tensor) -> np.ndarray:
    return (chw.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


@torch.no_grad()
def shadow_tile(shadow: torch.Tensor, target: torch.Tensor, paper_rgb: Sequence[float], darkness: float,
                outline_rgb: Sequence[float]) -> np.ndarray:
    img = _rgb(paper_rgb, shadow.device) * (1 - darkness * shadow)
    edge = contour(target[0] > 0.5)
    img = torch.where(edge[None], _rgb(outline_rgb, shadow.device).expand_as(img), img)
    return _to_uint8(img)


@torch.no_grad()
def target_tile(target: torch.Tensor) -> np.ndarray:
    return _to_uint8((1 - 0.6 * target).expand(3, -1, -1))


def write_comparison(path: Path, tiles: Mapping[str, np.ndarray], turntables: Mapping[str, Path]) -> Path:
    labelled = []
    for caption, tile in tiles.items():
        im = Image.fromarray(tile)
        ImageDraw.Draw(im).text((6, 6), caption, fill=(0, 0, 0))
        labelled.append(im)
    width = sum(im.width for im in labelled)
    rows = [Image.new("RGB", (width, max(im.height for im in labelled)), "white")]
    x = 0
    for im in labelled:
        rows[0].paste(im, (x, 0))
        x += im.width
    for caption, p in turntables.items():
        im = Image.open(p).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        ImageDraw.Draw(im).text((6, 6), caption, fill=(0, 0, 0))
        rows.append(im)
    out = Image.new("RGB", (width, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    out.save(path)
    return path


def write_summary_html(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> Path:
    """``rows`` each hold the metric ``columns`` plus ``comparison`` (path relative to ``path.parent``)."""
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = []
    for r in rows:
        cells = "".join(f"<td>{html.escape(_fmt(r.get(c)))}</td>" for c in columns)
        body.append(f"<tr>{cells}</tr>")
    figures = "".join(
        f"<h2>{html.escape(str(r['run']))}</h2><img src='{html.escape(r['comparison'])}'>"
        for r in rows if r.get("comparison"))
    path.write_text(
        "<!doctype html><meta charset='utf-8'><title>Shadow reshaping</title>"
        "<style>body{font-family:sans-serif;margin:16px;background:#fff;color:#111}"
        "img{max-width:100%;border:1px solid #ccc}td,th{padding:2px 8px;text-align:right}</style>"
        f"<h1>Shadow reshaping</h1><table><tr>{head}</tr>{''.join(body)}</table>{figures}",
        encoding="utf-8")
    return path


def _fmt(v: Any) -> str:
    return f"{v:.4g}" if isinstance(v, float) else "" if v is None else str(v)
