"""Improve the small reproduction without changing images between zoom levels."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "35-controlled-illusion"))
from compare import read, thumbnail, values

FAR_WIDTHS = (60, 80, 100)
WEIGHTS = (1.0, 3.5, 10.0)


def scaled(rgb, width):
    return F.interpolate(rgb, size=(round(width*1.5),width), mode="bicubic",
                         align_corners=False, antialias=True)


def tensor(image):
    return torch.from_numpy(values(image)).permute(2,0,1).unsqueeze(0).contiguous()


def physical(rgb):
    return torch.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055).pow(2.4))


def fit(original, target, far_weight, emphasize_near, optical):
    reprint = target.detach().clone().requires_grad_(True)
    solver = torch.optim.Adam([reprint], lr=0.018)
    far_targets = {width: scaled(original,width) for width in FAR_WIDTHS}
    emitted_targets = {width:scaled(physical(original),width) for width in FAR_WIDTHS} if optical else {}
    near_target = scaled(target,480)
    near_reference = scaled(original,480)
    importance = ((near_target-near_reference).abs().amax(dim=1,keepdim=True)*7).clamp(0,1)
    influence = 1 + emphasize_near*importance
    influence /= influence.mean()
    for _ in range(28):
        solver.zero_grad(set_to_none=True)
        near_residual = scaled(reprint,480) - near_target
        distance = (reprint - target).square().mean() * 0.12
        far = sum((scaled(reprint,w) - guide).square().mean() for w, guide in far_targets.items()) / len(far_targets)
        if optical:
            emitted=physical(reprint)
            far += 0.65 * sum((scaled(emitted,w)-guide).square().mean() for w,guide in emitted_targets.items()) / len(emitted_targets)
        loss = distance + (near_residual.square()*influence).mean() + far_weight * far
        loss.backward()
        solver.step()
        with torch.no_grad():
            reprint.clamp_(0,1)
    return Image.fromarray(np.rint(reprint.detach()[0].permute(1,2,0).numpy()*255).astype(np.uint8))


def residual_score(picture, base, target):
    rows = {}
    for width in (*FAR_WIDTHS, 140, 480):
        reference = values(thumbnail(base,width))
        expected = values(thumbnail(target,width)) - reference
        residual = values(thumbnail(picture,width)) - reference
        rows[width] = dict(original_mae=float(np.abs(residual).mean()),
                           retained_target_modulation=float(np.sum(residual * expected) / np.sum(expected**2)))
    return rows


def main(base, output, candidates, weights, emphasize_near, optical):
    output.mkdir(parents=True, exist_ok=True)
    reference = read(base)
    original = tensor(reference)
    font = ImageFont.truetype("segoeui.ttf", 16)
    results = {}
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    for path in candidates:
        image = read(path)
        if image.size != reference.size:
            raise ValueError(f"Dimension mismatch for {path}")
        target = tensor(image)
        out = output / f"{path.parent.name}-{path.stem}"
        out.mkdir(exist_ok=True)
        sheet = Image.new("RGB", (240*(len(weights)+1), 554), "#141417")
        draw = ImageDraw.Draw(sheet)
        records = {}
        for index, weight in enumerate((0.0,*weights)):
            art = fit(original,target,weight,emphasize_near,optical) if weight else image
            key = f"weight-{weight:g}"
            art.save(out / f"{key}.png")
            records[key] = residual_score(art, reference, image)
            x = index * 240
            draw.text((x+15,12),key,font=font,fill="white")
            sheet.paste(thumbnail(art,80),(x+80,42))
            sheet.paste(thumbnail(art,220),(x+10,185))
        sheet.save(out / "compare.png")
        results[out.name] = records
        print(out.name, {key:(round(measurements[80]["original_mae"],4),round(measurements[480]["retained_target_modulation"],3))
                         for key,measurements in records.items()}, flush=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--weights",type=float,nargs="+",default=list(WEIGHTS))
    parser.add_argument("--emphasize-near",type=float,default=0.0)
    parser.add_argument("--optical",action="store_true")
    args = parser.parse_args()
    main(args.reference,args.output,args.candidates,args.weights,args.emphasize_near,args.optical)
