"""Animate the measured fingerprint displacement after the static zoom reveal."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from branch import branch,guide
from compare import CANVAS,FPS,frame,read
from encode import STEPS,layout
from imprint import luminance,warp

LABELS=(8,15,22,28)
KEY_COUNT=10


def displacement_fields(source):
    estimates = [read(source/f"step-400-391-step-{step:02d}.png") for step in STEPS]
    estimates.append(read(source/"step-400-391.png"))
    lights=[luminance(image) for image in estimates]
    fields=[]
    for before,after,weight in zip(lights,lights[1:],(.62,.25,.13)):
        gradient=gaussian_filter((after-before)*weight,33)
        dy,dx=np.gradient(gradient)
        fields.append(np.stack((-dx,dy)))
    total=sum(fields)
    norm=np.quantile(np.hypot(*total),.88)
    return [field/norm for field in fields]


def process_frames(source,fingerprint):
    silhouette=layout(source)
    fields=displacement_fields(source)
    completed=np.zeros_like(fields[0])
    previous=branch(silhouette,guide(fingerprint),.45)[0]
    frames=[previous]
    for field in fields:
        for index in range(1,KEY_COUNT+1):
            phase=index/KEY_COUNT
            smooth=phase*phase*(3-2*phase)
            path=completed+smooth*field
            displaced,_=warp(fingerprint,path,22)
            picture,_=branch(silhouette,guide(displaced),.45)
            frames.append(picture)
        completed+=field
    return frames


def zoom(values,first,last):
    for index in range(values):
        yield round(first*(last/first)**(index/(values-1)))


def video(output,pictures):
    total_steps=len(pictures)-1
    frames_per_key=5
    command=[
        "ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{CANVAS[0]}x{CANVAS[1]}","-r",str(FPS),"-i","-",
        "-c:v","libx264","-crf","16","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(output),
    ]
    font=ImageFont.truetype("segoeui.ttf",19)
    with subprocess.Popen(command,stdin=subprocess.PIPE) as service:
        def write(art, scale, amount=1):
            rendered=frame(art,scale).tobytes()
            for _ in range(amount):
                service.stdin.write(rendered)

        write(pictures[0],80,45)
        for size in zoom(96,80,480):
            write(pictures[0],size)
        write(pictures[0],480,36)
        for index in range(total_steps):
            for subframe in range(frames_per_key):
                blend=Image.blend(pictures[index],pictures[index+1],subframe/frames_per_key)
                art=frame(blend,480)
                pen=ImageDraw.Draw(art)
                interval=index//KEY_COUNT
                detail=f"{LABELS[interval]:02d}  →  {LABELS[interval+1]:02d}"
                pen.text((734,64),f"DDIM  {detail}",font=font,fill="#c9cecb")
                service.stdin.write(art.tobytes())
        write(pictures[-1],480,44)
        for size in zoom(96,480,80):
            write(pictures[-1],size)
        write(pictures[-1],80,45)
        service.stdin.close()
        if service.wait()!=0:
            raise RuntimeError(f"Could not encode {output}")
    return sum([45,96,36,total_steps*frames_per_key,44,96,45])


def main(reference,source,output):
    output.mkdir(parents=True,exist_ok=True)
    pictures=process_frames(reference,read(source))
    total=video(output/"trace-development.mp4",pictures)
    for index,tick in enumerate(LABELS):
        pictures[index*KEY_COUNT].save(output/f"trace-{tick:02d}.png")
    record=dict(trace_steps=LABELS,computed_states=list(STEPS),key_frames=len(pictures),warp=22,total_video_frames=total,
                fps=FPS,source=source.name,denoising_seed=391,artwork_timing="interpolated display between captured stages")
    (output/"settings.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.reference,args.source,args.output)
