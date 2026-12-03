"""Check whether coloring the physical materials exposes otherwise hidden turns."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from search import poses, project


def signatures(points,n,material):
    contributions = np.stack([project(points[material==team],n) for team in range(3)])
    composite = np.sum(contributions*np.array([1,2,4])[:,None,None],axis=0)
    np.testing.assert_array_equal(composite!=0,project(points,n))
    return composite,contributions


def audit(model,cases,out):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as data:
        initial = data["points"]
    material = (initial[:,1]+n//2)//(n//3)
    original = json.loads(cases.read_bytes())
    rows = []
    for info in original:
        previous,next_state = poses(initial,n,info["actions"])[-2:]
        one,_ = signatures(previous,n,material)
        two,_ = signatures(next_state,n,material)
        different = int(np.count_nonzero(one!=two))
        rows.append(dict(walk=info["walk"],turn=info["turn"],changed_color_pixels=different,
                         moving=int(info["moving_voxels"])))

    depth = []
    for angles in product(range(4),repeat=3):
        actions = [(1,layer,q) for layer,q in zip((-1,0,1),angles) if q]
        last = poses(initial,n,actions)[-1]
        cells,mats = signatures(last,n,material)
        shared = mats.sum(axis=0)
        depth.append(dict(depth_turns=angles,mixtures=int(np.count_nonzero(shared>1)),
                          active_transmission_codes=np.unique(cells[cells>0]).tolist()))
    summary = dict(cases=len(original),changed_through_color=sum(q["changed_color_pixels"]>0 for q in rows),
                   moving_material_cases=sum(q["moving"]>0 for q in rows),
                   layered_color_pixels_per_depth_state_range=[int(x) for x in (
                       min(q["mixtures"] for q in depth),max(q["mixtures"] for q in depth))],
                   depth_combinations=len(depth),empty_slices=sum(q["moving"]==0 for q in rows),
                   cases_detail=rows,depth_detail=depth)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if not k.endswith("_detail")}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("exceptions",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    audit(a.model,a.exceptions,a.out)
