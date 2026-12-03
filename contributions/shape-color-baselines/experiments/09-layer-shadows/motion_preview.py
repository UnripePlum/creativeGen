"""Compare the same front quarter-turn at fixed angles with the actual renderer."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render import load_model, transform
from search import layer_mask


def compare(models,out):
    angles = [0,15,30,45,60,75,90]
    image = Image.new("RGB",(280*len(angles),193*len(models)),"#172128")
    draw = ImageDraw.Draw(image)
    stats = []
    for row,model in enumerate(models):
        info,scene,tags,_,_ = load_model(model,.11,(700,394),1,.31,"glass",signed=True,
                                         penumbra=.25,tilt=(.75,.65))
        axis,layer,sign = info["moves"][0]
        active = layer_mask(tags,scene.n,axis,layer)
        sizes = []
        for col,angle in enumerate(angles):
            position,normal = transform(scene.faces,scene.normal,active,axis,np.deg2rad(angle*sign))
            view = scene.render(position,normal)
            sizes.append(int(scene.wall_mask().sum()))
            image.paste(view.resize((280,158),Image.Resampling.LANCZOS),(280*col,row*193+28))
            if row==0:
                draw.text((280*col+10,5),f"{angle} degrees",fill="#f3dec0")
        draw.text((10,row*193+189-9),model.stem,fill="#f3dec0")
        stats.append(dict(model=model.name,angles=angles,wall_coverage=sizes))
    out.mkdir(parents=True,exist_ok=True)
    image.save(out/"first-turns.jpg",quality=94)
    (out/"first-turns.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("models",nargs="+",type=Path)
    a = p.parse_args()
    compare(a.models,a.out)
