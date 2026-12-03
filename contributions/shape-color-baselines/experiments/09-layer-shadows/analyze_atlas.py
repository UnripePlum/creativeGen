"""Measure visible changes for all 192 possible one-click depth turns."""

import argparse
import base64
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw


def inspect(atlas,out):
    source = atlas.read_text(encoding="utf-8")
    shared = re.search(r"const frames=(\[.*?\]);",source)
    if shared is None:
        raise ValueError("Did not find the 64 encoded pictures")
    views = []
    for data in json.loads(shared[1]):
        with Image.open(BytesIO(base64.b64decode(data))) as frame:
            w,h = frame.size
            crop = frame.convert("RGB").crop((int(w*.55),int(.05*h),int(w*.95),int(h*.83)))
            views.append(np.asarray(crop,dtype=np.int16))
    assert len(views)==64
    moves = []
    for at,rotation in enumerate(product(range(4),repeat=3)):
        for i in range(3):
            new = list(rotation)
            new[i] = (new[i]+1)%4
            ahead = int(np.ravel_multi_index(new,(4,4,4)))
            delta = np.max(np.abs(views[at]-views[ahead]),axis=2)
            count = int((delta>=18).sum())
            moves.append(dict(initial=at,turn_layer=i,after=ahead,wall_pixels_changed=count,
                              wall_fraction=float(count/delta.size)))
    data = np.array([[m["wall_pixels_changed"] for m in moves if m["turn_layer"]==i] for i in range(3)])
    out.mkdir(parents=True,exist_ok=True)
    board = Image.new("RGB",(2*250,3*220),"#161e24")
    note = ImageDraw.Draw(board)
    labels = ("Light-side layer", "Middle layer", "Wall-side layer")
    for i,name in enumerate(labels):
        first = min((q for q in moves if q["turn_layer"]==i),key=lambda r:r["wall_pixels_changed"])
        note.text((10,i*220+7),f"{name}   ·   smallest change {first['wall_pixels_changed']:,} px",fill="#eddcbc")
        for j,k in enumerate(("initial","after")):
            sample = Image.fromarray(views[first[k]].astype(np.uint8))
            sample.thumbnail((225,189),Image.Resampling.LANCZOS)
            board.paste(sample,(j*250+(250-sample.width)//2,i*220+25))
    board.save(out/"least-visible-atlas-turns.jpg",quality=92)
    report = dict(pictures=len(views),tested=len(moves),visible_changes=int(np.count_nonzero(data)),
                  threshold=18,minimum_by_layer=data.min(axis=1).tolist(),
                  median_by_layer=np.median(data,axis=1).tolist(),moves=moves)
    (out/"atlas-audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="moves"}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    inspect(a.atlas,a.out)
