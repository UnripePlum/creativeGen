"""Create reproducible signal-print training variants of one public-domain reproduction."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"36-near-image"))
from branch import branch, guide
from encode import BANDS, HEIGHT, PITCH, WIDTH, raster
from compare import values

SOURCE = "https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg"
CAPTIONS = {
    "plain": "A sparse portrait of Mona Lisa by Leonardo da Vinci transmitted as twelve narrow white red green and blue electrical waves, solid black background",
    "whorl": "A sparse portrait of Mona Lisa by Leonardo da Vinci transmitted as twelve narrow white red green and blue electrical waves with a delicate fingerprint whorl in the dark gaps",
    "eye": "A sparse portrait of Mona Lisa by Leonardo da Vinci transmitted as twelve narrow white red green and blue electrical waves with a luminous outlined eye in the dark gaps",
}


def tone_variant(image, rng):
    xsize, ysize = image.size
    scale = rng.uniform(.89,1)
    cx,cy = rng.uniform(.47,.53),rng.uniform(.45,.55)
    rect = (max(0,cx-scale/2),max(0,cy-scale/2),min(1,cx+scale/2),min(1,cy+scale/2))
    cropped = image.crop(tuple(round(v*s) for v,s in zip(rect,(xsize,ysize,xsize,ysize))))
    fitted = ImageOps.fit(cropped,(WIDTH,HEIGHT),Image.Resampling.LANCZOS)
    artwork = fitted.resize((BANDS,HEIGHT),Image.Resampling.BOX)
    palette = (values(artwork) ** rng.uniform(.86,1.17)) * rng.uniform(.86,1.10,(1,1,3))
    return palette.clip(0,1)*rng.uniform(.27,.40)


def wave_layout(budget, rng):
    white = budget.min(axis=2,keepdims=True)
    widths = PITCH*np.concatenate((white,budget-white),axis=2)
    drift = gaussian_filter1d(rng.standard_normal((HEIGHT,BANDS)),rng.uniform(5,16),axis=0)
    drift *= 2.0/max(drift.std(),1e-4)
    offset = (rng.uniform(9,20,(1,BANDS))+drift).clip(3,29)
    gap = np.zeros_like(widths)
    gap[...,1:] = rng.uniform(.25,1.55,(1,BANDS,3))
    ends = offset[...,None] + (widths+gap).cumsum(axis=2)
    starts = ends - widths
    assert ends.max() < PITCH
    initial = raster(starts,ends).reshape(HEIGHT,WIDTH,3)
    image = Image.fromarray(np.rint(initial.clip(0,1)*255).astype(np.uint8))
    return starts,ends,widths,gap,budget,image


def whorl(rng):
    y,x = np.indices((HEIGHT,WIDTH),dtype=np.float32)
    x = (x-WIDTH*rng.uniform(.46,.54))/(WIDTH*rng.uniform(.33,.47))
    y = (y-HEIGHT*rng.uniform(.42,.54))/(HEIGHT*rng.uniform(.29,.45))
    radius = np.hypot(x+0.10*np.sin(3*y),y+0.09*np.sin(4*x))
    phase = radius*rng.uniform(13,20)+np.arctan2(y,x)/(2*np.pi)
    ridges = ((np.cos(2*np.pi*phase)-.1)*1.7).clip(0,1)
    support = ((1.12-radius)*11).clip(0,1)
    return Image.fromarray(np.rint(ridges*support*255).astype(np.uint8)).convert("RGB")


def eye(rng):
    image = Image.new("RGB",(WIDTH,HEIGHT),"black")
    draw = ImageDraw.Draw(image)
    cx,cy = WIDTH*rng.uniform(.46,.54),HEIGHT*rng.uniform(.36,.52)
    width,height = WIDTH*rng.uniform(.54,.76),HEIGHT*rng.uniform(.12,.19)
    x = np.linspace(-1,1,120)
    amplitude = (1-x*x)**.84 * height*.5
    for sign in (-1,1):
        draw.line(list(zip(cx+x*width*.5,cy+sign*amplitude)),fill="#e8e8e8",width=7)
    for ratio in (.25,.10):
        r = width*ratio*.65
        draw.ellipse((cx-r,cy-r,cx+r,cy+r),outline="#dddddd",width=7)
    return image


def generate(source, output, count, seed):
    output.mkdir(parents=True,exist_ok=True)
    with Image.open(source) as incoming:
        portrait = incoming.convert("RGB")
    records = []
    for i in range(count):
        rng=np.random.default_rng(seed+i)
        geometry=wave_layout(tone_variant(portrait,rng),rng)
        variant=("plain","whorl","whorl","eye")[i%4]
        art=geometry[-1]
        if variant!="plain":
            near=whorl(rng) if variant=="whorl" else eye(rng)
            art,_=branch(geometry,guide(near),rng.uniform(.23,.51))
        filename=f"{i:04d}-{variant}.png"
        art.resize((576,864),Image.Resampling.LANCZOS).save(output/filename)
        records.append(dict(file=filename,variant=variant,caption=CAPTIONS[variant],seed=seed+i))
        if i%16==15:
            print(i+1,"training renders",flush=True)
    manifest=dict(source=SOURCE,sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  source_type="public-domain reproduction; algorithmic transformations",size=[576,864],records=records)
    (output/"dataset.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--count",type=int,default=64)
    parser.add_argument("--seed",type=int,default=11700)
    args=parser.parse_args()
    generate(args.source,args.output,args.count,args.seed)
