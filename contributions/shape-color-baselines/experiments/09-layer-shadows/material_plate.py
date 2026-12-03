"""Show how each physical material contributes to the shot at a named pose."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from search import layer_mask, pixel_ids, poses, project


def plate(model,film,out):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as data:
        points,expected = data["points"],data["shadows"]
    groups = [layer_mask(points,n,1,i) for i in (-1,0,1)]
    locations = poses(points,n,info["moves"])
    paper = np.array([239,228,199],dtype=float)
    ambient = np.array([23,28,32],dtype=float)
    filters = np.array([[.17,.71,.81],[.87,.50,.18],[.48,.34,.77]],dtype=float)
    width = 1520
    canvas = Image.new("RGB",(width,920),"#141d24")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf",23)
    small = ImageFont.truetype("C:/Windows/Fonts/bahnschrift.ttf",16)
    for x,label in zip((18,556,797,1038,1279),("SCULPTURE AND WALL","TEAL","AMBER","VIOLET","COMBINED")):
        draw.text((x,13),label,fill="#f3dfbc",font=font)
    figures = []
    for j,(step,name) in enumerate(zip(info["checkpoints"],info["subjects"])):
        after = locations[step]
        flags = np.stack([project(after[vol],n) for vol in groups])
        np.testing.assert_array_equal(np.logical_or.reduce(flags),expected[j])
        covers = flags.sum(axis=0)
        y = 58+ j*286
        with Image.open(film/f"state-{step}.png") as still:
            art = still.convert("RGB"); art.thumbnail((520,267),Image.Resampling.LANCZOS)
        canvas.paste(art,(18,y))
        for i in range(4):
            default = np.ones((n,n,3),dtype=float)
            for k,mask in enumerate(flags):
                if i==k or i==3:
                    default[mask] *= filters[k]
            color = np.rint(ambient+(paper-ambient)*default).clip(0,255).astype(np.uint8)
            shot = Image.fromarray(color).resize((223,223),Image.Resampling.NEAREST)
            canvas.paste(shot,(556+i*241,y))
            if i<3:
                described = int(np.count_nonzero(flags[i]&(covers==1)))
                label = f"{described} exclusive grid pixels"
            else:
                described = int(np.count_nonzero(covers>1))
                label = f"{described} pixels mix colors"
            draw.text((556+i*241,y+232),label,fill="#d4c6af",font=small)
        figures.append(dict(pose=step,subject=name,
                            colors_alone=[int((f&(covers==1)).sum()) for f in flags],
                            colors_mixed=int((covers>1).sum()),silhouette_pixels=int((covers>0).sum())))
    out.mkdir(parents=True,exist_ok=True)
    canvas.save(out/"material-contributions.jpg",quality=94)
    (out/"material-contributions.json").write_text(json.dumps(figures,indent=2),encoding="utf-8")
    print(json.dumps(figures),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("film",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    plate(a.model,a.film,a.out)
