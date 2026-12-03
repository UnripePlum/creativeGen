"""Compare raw VAE outputs of style checkpoints on held-out noise seeds."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"32-monalisa-zoom"))
from lora import attach
from render import MODEL,REVISION,model
from train import load_adapter
from dataset import CAPTIONS
from compare import read,thumbnail,values

import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageFont
from scipy.signal import find_peaks
import torch

WIDTH,STEPS=672,28
NEGATIVE="frame, text, writing, letters, monitor, human hands outside the image, muted mixed colors, background objects"


def metrics(picture,reference):
    rgb=values(picture)
    lit=rgb.max(axis=-1)>31/255
    palette=np.asarray([[1,1,1],[1,0,0],[0,1,0],[0,0,1]],dtype=np.float32)
    if np.any(lit):
        pure=(((rgb[lit,None,:]-palette)**2).sum(axis=-1).min(axis=1)<.09).mean()
    else:
        pure=0
    luma=rgb @ np.array([.2126,.7152,.0722])
    spectrum=(np.abs(np.fft.rfft(luma,axis=1))**2).mean(axis=0)
    station=float(spectrum[11:14].sum()/np.maximum(spectrum[1:30].sum(),1e-10))
    dominant=int(np.argmax(spectrum[5:80])+5)
    counts=[
        len(find_peaks(row,prominence=.15,distance=5)[0])
        for row in rgb[::8].max(axis=2)
    ]
    near=values(thumbnail(picture,80).filter(ImageFilter.GaussianBlur(2)))
    ref=values(thumbnail(reference,80).filter(ImageFilter.GaussianBlur(2)))
    return dict(active_fraction=float(lit.mean()),primary_fraction=float(pure),dominant_horizontal_frequency=dominant,
                median_bright_ridges=float(np.median(counts)),twelve_band_energy=station,
                blurred80_mae=float(np.abs(near-ref).mean()))


def main(checkpoints,seeds,conditions,reference_path,output,width,guidance):
    output.mkdir(parents=True,exist_ok=True)
    reference=read(reference_path)
    pipe=model()
    attach(pipe.unet)
    pipe.enable_model_cpu_offload()
    results=[]
    for choice in checkpoints:
        label,filename=choice.split("=",1)
        if filename=="base":
            pipe.unet.disable_adapters()
        else:
            load_adapter(pipe.unet,Path(filename))
            pipe.unet.enable_adapters()
        for seed in seeds:
            for condition in conditions:
                picture=pipe(prompt=CAPTIONS[condition],negative_prompt=NEGATIVE,width=width,height=width*3//2,
                             num_inference_steps=STEPS,guidance_scale=guidance,
                             generator=torch.Generator().manual_seed(seed)).images[0]
                key=f"{label}-{seed}-{condition}"
                picture.save(output/f"{key}.png")
                measurements=metrics(picture,reference)
                results.append(dict(file=f"{key}.png",label=label,seed=seed,prompt=condition,**measurements))
                print(key,measurements,flush=True)
    png=Image.new("RGB",(220*len(checkpoints),410*len(seeds)*len(conditions)),"#111215")
    draw=ImageDraw.Draw(png)
    font=ImageFont.truetype("segoeui.ttf",15)
    frame_lookup={(entry["label"],entry["seed"],entry["prompt"]):entry["file"] for entry in results}
    for yi,(seed,key) in enumerate((seed,key) for seed in seeds for key in conditions):
        for xi,choice in enumerate(checkpoints):
            name=choice.split("=",1)[0]
            image=read(output/frame_lookup[name,seed,key])
            x,y=xi*220,yi*410
            draw.text((x+11,y+13),f"{name} · {seed} · {key}",font=font,fill="white")
            png.paste(thumbnail(image,80),(x+70,y+41))
            png.paste(thumbnail(image,150),(x+35,y+172))
    png.save(output/"comparison.png")
    manifest=dict(model=MODEL,revision=REVISION,checkpoints=checkpoints,weights_scope="SDXL U-Net",
                  steps=STEPS,size=[width,width*3//2],guidance=guidance,
                  negative=NEGATIVE,conditions=CAPTIONS,results=results)
    (output/"settings.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("checkpoints",nargs="+")
    parser.add_argument("--seeds",nargs="+",type=int,default=[391,807])
    parser.add_argument("--conditions",nargs="+",choices=tuple(CAPTIONS),default=["plain","whorl"])
    parser.add_argument("--width",type=int,default=WIDTH)
    parser.add_argument("--guidance",type=float,default=6.0)
    args=parser.parse_args()
    if args.width<=0 or args.width%16:
        parser.error("--width must be a positive multiple of 16")
    main(args.checkpoints,args.seeds,args.conditions,args.reference,args.output,args.width,args.guidance)
