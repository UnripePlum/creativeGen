"""Test texture-defined figure/ground at a matched average brightness."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_closing, gaussian_filter, label

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "35-controlled-illusion"))
from compare import read, thumbnail, values
from local_light import from_cells, to_cells

SETTINGS = (
    ("slanted-13", 0.13, 8, "slanted"),
    ("slanted-23", 0.23, 8, "slanted"),
    ("slanted-32", 0.32, 8, "slanted"),
    ("negative-23", 0.23, 8, "negative"),
    ("chromatic-23", 0.23, 8, "chromatic"),
    ("slanted-wide", 0.23, 12, "slanted"),
)


def eye_regions(source, size):
    gray = values(source.convert("L").resize(size, Image.Resampling.LANCZOS))
    boundary = binary_closing(gray > max(0.28, gray.max()*0.43), iterations=6)
    components, count = label(~boundary)
    exterior = np.unique(np.concatenate([components[0], components[-1], components[:,0], components[:,-1]]))
    interior = [i for i in range(1,count+1) if i not in exterior]
    substantial = sorted(interior, key=lambda i: np.count_nonzero(components==i), reverse=True)[:3]
    if not substantial or max(np.count_nonzero(components==i) for i in substantial) < 0.025*gray.size:
        raise ValueError("The input does not contain a reliably closed eyelid")
    eye = gaussian_filter((boundary | np.isin(components, substantial)).astype(np.float32), 2)
    pupil_id = int(components[int(gray.shape[0]*.417),gray.shape[1]//2])
    pupil = gaussian_filter((components==pupil_id).astype(np.float32), 1.5) if pupil_id in substantial else np.zeros_like(gray)
    return eye, pupil


def texture(original, eye, pupil, level, period, mode):
    h,w,_ = original.shape
    y,x = np.ogrid[:h,:w]
    positive = np.cos(2*np.pi*(x+y)/period)
    negative = np.cos(2*np.pi*(x-y)/period)
    if mode == "negative":
        detail = (1-eye)*positive
    else:
        detail = (1-eye)*positive + (eye-pupil)*negative + pupil*0.5*(positive+negative)
    # Remove exact 80px box-measurement means from modulation before adding it.
    blocks = to_cells(detail, 12)
    local = from_cells(blocks - blocks.mean(axis=(2,3), keepdims=True)).clip(-1,1)
    mean_plate = original*(1-level) + level*(1-original.max(axis=2))[...,None]
    color = np.array([1.0, -0.72, 0.25]) if mode=="chromatic" else np.ones(3)
    gap = (1-original.max(axis=2))
    image = (mean_plate + level*.93*(local*gap)[...,None]*color).clip(0,1)
    return Image.fromarray(np.rint(image*255).astype(np.uint8))


def main(reference, source, output):
    output.mkdir(parents=True, exist_ok=True)
    original = read(reference)
    rgb = values(original)
    eye,pupil = eye_regions(read(source), original.size)
    Image.fromarray(np.rint(eye*255).astype(np.uint8)).save(output/"eye-region.png")
    metrics = {}
    sheet = Image.new("RGB",(220*len(SETTINGS),523),"#111215")
    font = ImageFont.truetype("segoeui.ttf", 15)
    draw = ImageDraw.Draw(sheet)
    for i,(name,*params) in enumerate(SETTINGS):
        candidate = texture(rgb, eye, pupil, *params)
        neutral = texture(rgb, np.zeros_like(eye), np.zeros_like(pupil), *params)
        candidate.save(output/f"{name}.png")
        measures = {}
        for width in (80,140,480):
            cut = values(thumbnail(candidate,width))
            measures[width] = dict(original_mae=float(np.abs(cut-values(thumbnail(original,width))).mean()),
                                   appearance_vs_neutral=float(np.abs(cut-values(thumbnail(neutral,width))).mean()))
        metrics[name] = measures
        x=i*220
        draw.text((x+12,15),name,font=font,fill="white")
        sheet.paste(thumbnail(candidate,80),(x+70,44))
        sheet.paste(thumbnail(candidate,210),(x+5,185))
    sheet.save(output/"compare.png")
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("motif",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.reference,args.motif,args.output)
