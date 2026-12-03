"""Build a small offline exhibit of the colored attenuation behind the sculpture."""

import argparse
import json
from itertools import product
from pathlib import Path
import re

import numpy as np

from search import layer_mask, pixel_ids


def build(model,atlas,out):
    scene = json.loads(model.with_suffix(".json").read_bytes())
    n = scene["n"]
    with np.load(model) as archive:
        points,expected = archive["points"],archive["depth_shadows"]
    fields = [np.bincount(pixel_ids(points[layer_mask(points,n,1,j)],n),minlength=n*n).reshape(n,n)
              for j in (-1,0,1)]
    for i,winding in enumerate(product(range(4),repeat=3)):
        actual = np.logical_or.reduce([np.rot90(m,-r)>0 for m,r in zip(fields,winding)])
        np.testing.assert_array_equal(actual,expected[i])
    text = atlas.read_text(encoding="utf-8")
    frames = re.search(r"const frames=(\[.*?\]);",text)
    if frames is None or len(json.loads(frames[1]))!=64:
        raise ValueError("Bad Atlas media array")
    spec = dict(n=n,layers=[m.ravel().tolist() for m in fields])
    template = Path(__file__).with_name("light_lab.html").read_text(encoding="utf-8")
    page = template.replace("__FRAMES__",frames[1]).replace("__FIELDS__",json.dumps(spec,separators=(",",":")))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(page,encoding="utf-8")
    print(json.dumps(dict(poses=64,exact_flat_grid=64,materials=3,pixels_per_layer=n*n)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("atlas",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    build(a.model,a.atlas,a.out)
