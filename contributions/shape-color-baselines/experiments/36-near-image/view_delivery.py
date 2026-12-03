"""Encode the same zoom with two video pixels per artwork-display pixel."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import numpy as np

EXPERIMENTS=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(EXPERIMENTS/"35-controlled-illusion"),str(EXPERIMENTS/"32-monalisa-zoom")]
from compare import CANVAS,FPS,frame,read,values
from make_demo import scale_sequence


def encode_preview(im, movie, scale):
    dimensions=tuple(value*scale for value in CANVAS)
    command=[
        "ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{dimensions[0]}x{dimensions[1]}","-r",str(FPS),"-i","-","-c:v","libx264",
        "-crf","14","-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(movie),
    ]
    previous=0
    with subprocess.Popen(command,stdin=subprocess.PIPE) as codec:
        for width in scale_sequence(80,round(3.2*FPS)):
            if width!=previous:
                display=frame(im,width).resize(dimensions,Image.Resampling.NEAREST)
                pixels=display.tobytes()
                previous=width
            codec.stdin.write(pixels)
        codec.stdin.close()
        if codec.wait():
            raise RuntimeError(f"Could not encode {movie}")


def color_error(im,movie,scale):
    command=[
        "ffmpeg","-v","error","-i",str(movie),"-vf","select=eq(n\\,0)+eq(n\\,167)+eq(n\\,356)",
        "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","-",
    ]
    buffer=subprocess.check_output(command)
    w,h=CANVAS
    raster=np.frombuffer(buffer,np.uint8).reshape((3,h*scale,w*scale,3))
    error={}
    for i,width in enumerate((80,480)):
        sample=values(Image.fromarray(raster[i]).resize(CANVAS,Image.Resampling.BOX))
        source=values(frame(im,width))
        height=int(width*1.5)
        crop=np.s_[(h-height)//2:(h+height)//2,(w-width)//2:(w+width)//2]
        delta=sample[crop]-source[crop]
        error[width]=dict(color_error=float(np.abs(delta).mean()),
                          luma_error=float(np.abs(delta @ np.array([.2126,.7152,.0722])).mean()))
    if np.abs(raster[0].astype(np.float32)-raster[-1]).mean() > 1:
        raise RuntimeError("Opening and final zoom frames diverge")
    return error


def main(artwork,basic,output):
    output.mkdir(parents=True,exist_ok=True)
    picture=read(artwork)
    movie=output/"zoom-hires.mp4"
    encode_preview(picture,movie,2)
    metrics={"base":color_error(picture,basic,1),"hires":color_error(picture,movie,2)}
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n",encoding="utf-8")
    print(metrics,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artwork",type=Path)
    parser.add_argument("base_video",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.artwork,args.base_video,args.output)
