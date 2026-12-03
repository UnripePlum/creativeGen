"""Compare the digital-color weave with one that conserves emitted RGB light."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from branch import guide
from compare import read, thumbnail, values
from encode import BANDS, HEIGHT, PALETTE, PITCH, WIDTH
from transport import take_weighted

AMOUNTS = (0.12, 0.24, 0.42, 0.62)


def to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb+0.055)/1.055)**2.4)


def to_srgb(linear):
    return np.where(linear <= 0.0031308, linear*12.92, 1.055*linear**(1/2.4)-0.055)


def optical_view(image, width):
    linear = to_linear(values(image))
    size = (width, round(width*1.5))
    channels = [np.asarray(Image.fromarray(channel).resize(size,Image.Resampling.LANCZOS))
                for channel in np.moveaxis(linear,-1,0)]
    return to_srgb(np.stack(channels,axis=-1).clip(0,1))


def generate(base, scores, amount):
    white = base.min(axis=3, keepdims=True)
    parts = np.concatenate((white,base-white), axis=3)
    divisor = scores[...,0,:].max(axis=2) * amount
    additions = np.zeros_like(base)
    room = 1 - base.max(axis=3)
    emitted = parts.sum(axis=2)
    moved = np.zeros_like(emitted)
    for color in range(4):
        weight = scores[...,color,:]
        capacity = np.minimum(128 * weight,room).sum(axis=2)
        aperture = np.minimum(emitted[...,color]*divisor,capacity*0.96)
        placement = take_weighted(aperture[...,None], weight, room)
        additions += placement[...,None]*PALETTE[color]
        moved[...,color] = aperture
        room = (room-placement).clip(0,1)
    stock = parts*(1-(moved/emitted.clip(1e-10))[:,:,None,:])
    result = stock @ PALETTE + additions
    error = np.abs(result.mean(axis=2)-base.mean(axis=2)).max()
    if result.max() > 1+1e-8 or error > 1e-8:
        raise RuntimeError(f"Physical color integral or gamut failed: {error}")
    native = to_srgb(result.reshape(HEIGHT,WIDTH,3).clip(0,1))
    return Image.fromarray(np.rint(native*255).astype(np.uint8)), float(moved.sum()/emitted.sum())


def main(original, sources, output):
    output.mkdir(parents=True, exist_ok=True)
    template = read(original)
    baseline = to_linear(values(template).reshape(HEIGHT,BANDS,PITCH,3)).astype(np.float64)
    font = ImageFont.truetype("segoeui.ttf", 16)
    metrics = {}
    for source in sources:
        target = output/source.stem
        target.mkdir(exist_ok=True)
        choice = guide(read(source))
        sheet = Image.new("RGB",(260*len(AMOUNTS),573),"#121316")
        draw = ImageDraw.Draw(sheet)
        records = {}
        for index,amount in enumerate(AMOUNTS):
            picture, sent = generate(baseline,choice,amount)
            key = f"optical-{round(amount*100)}"
            picture.save(target/f"{key}.png")
            small = thumbnail(picture,80)
            difference = float(np.abs(optical_view(picture,80)-optical_view(template,80)).mean())
            quantized = to_linear(values(picture).reshape(HEIGHT,BANDS,PITCH,3))
            records[key] = dict(physically_transferred_fraction=sent, optical_80_mae=difference,
                                digital_80_mae=float(np.abs(values(small)-values(thumbnail(template,80))).mean()),
                                row_rgb_max_error=float(np.abs(quantized.mean(axis=2)-baseline.mean(axis=2)).max()))
            x = index * 260
            draw.text((x+15,15),key,font=font,fill="white")
            sheet.paste(small,(x+90,46))
            sheet.paste(thumbnail(picture,240),(x+10,185))
        sheet.save(target/"compare.png")
        metrics[source.stem]=records
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("motifs",type=Path,nargs="+")
    args=parser.parse_args()
    main(args.reference,args.motifs,args.output)
