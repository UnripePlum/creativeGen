"""Build a self-contained puzzle using the already rendered 64 stage states."""

import argparse
import base64
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


def package(atlas,model,out):
    contents = atlas.read_text(encoding="utf-8")
    encoded = re.search(r"const frames=(\[.*?\]);",contents)
    if encoded is None:
        raise ValueError("The atlas has no embedded frame array")
    frames = json.loads(encoded[1])
    with np.load(model) as data:
        masks = data["depth_shadows"]
    assert len(frames)==len(masks)==64
    assert len({mask.tobytes() for mask in masks})==64
    all_states = tuple(product(range(4),repeat=3))
    options = []
    used = []
    for difficulty in (1,2,3,4,5):
        expected = [i for i,p in enumerate(all_states) if sum(min(z,4-z) for z in p)==difficulty]
        limit = [0,*used]
        # Spread questions across visibly different results so the player can
        # recognize the difference among poses without having to count pixels.
        i = max(expected,key=lambda j:min(np.count_nonzero(masks[i]^masks[j]) for i in limit))
        used.append(i)
        shadow = Image.fromarray(np.where(masks[i],32,231).astype(np.uint8))
        shadow = shadow.resize((192,192),Image.Resampling.NEAREST)
        with BytesIO() as blob:
            shadow.save(blob,format="PNG")
            picture = base64.b64encode(blob.getvalue()).decode("ascii")
        options.append(dict(target=i,minimum=difficulty,preview=picture))
    template = Path(__file__).with_name("puzzle.html").read_text(encoding="utf-8")
    page = template.replace("__FRAMES__",json.dumps(frames)).replace("__GOALS__",json.dumps(options))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(page,encoding="utf-8")
    print(json.dumps(dict(states=len(frames),goals=[{k:v for k,v in p.items() if k!="preview"} for p in options])),
          flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    package(args.atlas,args.model,args.out)
