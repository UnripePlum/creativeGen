"""Use actual SDXL clean-prediction changes to warp the ridges of a generated print."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

from branch import branch, guide
from compare import read, thumbnail, values
from encode import HEIGHT, LUMA, STEPS, WIDTH, layout

STRENGTHS = (0, 22, 44, 67)


def luminance(image):
    adjusted = image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    return values(adjusted) @ LUMA


def velocity(final, history, seed):
    early, middle, late = [
        luminance(read(history / f"step-400-{seed}-step-{tick:02d}.png"))
        for tick in STEPS
    ]
    mixed = .62*(middle-early) + .25*(late-middle) + .13*(luminance(final)-late)
    potential = gaussian_filter(mixed, sigma=33)
    dy, dx = np.gradient(potential)
    vx, vy = dy, -dx
    norm = np.quantile(np.hypot(vx, vy),.88)
    if norm <= 1e-8:
        raise ValueError(f"SDXL trajectory {seed} produced no velocity")
    return np.stack((vy,vx))/norm


def warp(image, flow, amount):
    grid = np.indices((HEIGHT,WIDTH),dtype=np.float32)
    # Scaling and squaring of a smooth displacement keeps ridges continuous.
    mapping = grid-flow*(amount/32)
    for _ in range(5):
        mapping = np.stack([map_coordinates(axis,mapping,order=1,mode="nearest") for axis in mapping])
    before = np.asarray(image.resize((WIDTH,HEIGHT),Image.Resampling.LANCZOS))
    after = np.stack([map_coordinates(channel,mapping,order=1,mode="nearest") for channel in np.moveaxis(before,-1,0)],axis=2)
    displacement = np.hypot(*(mapping-grid))
    if not np.isfinite(displacement).all():
        raise RuntimeError("Nonfinite ridge displacement")
    return Image.fromarray(after), float(np.sqrt(np.mean(displacement**2)))


def main(reference_dir, alternates, guide_path, output):
    output.mkdir(parents=True,exist_ok=True)
    fresh = read(guide_path)
    original = layout(reference_dir)
    far = values(thumbnail(original[-1],80))
    font = ImageFont.truetype("segoeui.ttf",16)
    records = {}
    for seed, folder in ((391,reference_dir),(94,alternates),(392,alternates)):
        field = velocity(read(folder / f"step-400-{seed}.png"), folder, seed)
        out = output/str(seed)
        out.mkdir(exist_ok=True)
        sheet = Image.new("RGB",(246*len(STRENGTHS),553),"#141417")
        draw = ImageDraw.Draw(sheet)
        conditions = {}
        for index,strength in enumerate(STRENGTHS):
            displaced, motion = warp(fresh,field,strength)
            key = f"drift-{strength}"
            displaced.save(out/f"{key}-ridge.png")
            result, transfer = branch(original,guide(displaced),.45)
            result.save(out/f"{key}.png")
            small = thumbnail(result,80)
            x = index*246
            draw.text((x+20,15),f"Path {seed}, {key}",font=font,fill="white")
            sheet.paste(small,(x+83,44))
            sheet.paste(thumbnail(result,230),(x+8,186))
            conditions[key]=dict(displacement_rms=motion,rgb_quantity_moved=transfer,
                                 mae_at_80=float(np.abs(values(small)-far).mean()))
        sheet.save(out/"compare.png")
        records[seed]=conditions
    document=dict(source=guide_path.name, fixed_portrait_seed=391, traces=list(STEPS), results=records)
    (output/"settings.json").write_text(json.dumps(document,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("alternates",type=Path)
    parser.add_argument("motif",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.source,args.alternates,args.motif,args.output)
