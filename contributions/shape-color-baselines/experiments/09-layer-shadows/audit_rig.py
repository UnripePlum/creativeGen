"""Verify continuous slab separation for the rounded mesh used on screen."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from continuous import volume_surface
from render import transform
from search import layer_mask, rotate


def check(model,out,smooth=.31,protect_thin=False,clearance=.11,route=None):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as data:
        faces,normals,_,centers = volume_surface(data["points"],n,clearance,smooth,protect_thin=protect_thin)
    if route is not None:
        spec["moves"] = json.loads(route.read_bytes())["selected"]["turns"]
        home,home_slots=faces.copy(),centers.copy()
    width = n//3
    smallest = np.inf
    stages = []
    for step in range(len(spec["moves"])+1):
        residual = width*.5-np.abs(faces-centers[:,None])
        assert residual.min()>=clearance/2-1e-4
        minimum = float(residual.min())
        smallest = min(smallest,minimum)
        for axis,layer in product(range(3),(-1,0,1)):
            active = layer_mask(centers,n,axis,layer)
            if not np.any(active) or np.all(active):
                continue
            fixed = faces[~active,:,axis]
            lo,hi = faces[active,:,axis].min(),faces[active,:,axis].max()
            assert np.all((fixed<lo)|(fixed>hi))
        stages.append(dict(pose=step,distance_from_seam=minimum,occupied_slots=len(np.unique(centers,axis=0))))
        if step==len(spec["moves"]):
            break
        axis,layer,sign = spec["moves"][step]
        active = layer_mask(centers,n,axis,layer)
        assert np.any(active) and np.any(~active)
        angle = sign*np.pi/2
        # Along this axis the rotation leaves every coordinate invariant.
        for portion in (.125,.25,.5,.75,.875):
            proposed,_ = transform(faces,normals,active,axis,portion*angle)
            np.testing.assert_array_equal(faces[:,:,axis],proposed[:,:,axis])
            np.testing.assert_array_equal(faces[~active],proposed[~active])
        faces,normals = transform(faces,normals,active,axis,angle)
        centers[active] = np.rint(rotate(centers[active],axis,angle)).astype(centers.dtype)
    report = dict(pose_count=len(stages),quarter_turns=len(spec["moves"]),wall_sampling_independent=True,
                  signed_surface_clearance_requested=clearance,all_axes_separated_at_each_hold=True,
                  min_per_side_clearance=smallest,minimum_separation_lower_bound=2*smallest,poses=stages)
    if route is not None:
        np.testing.assert_array_equal(centers,home_slots)
        np.testing.assert_allclose(faces,home,atol=2e-9,rtol=0)
        report["closed_rigid_mesh"] = True
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--smooth",type=float,default=.31)
    parser.add_argument("--protect-thin",action="store_true")
    parser.add_argument("--clearance",type=float,default=.11)
    parser.add_argument("--route",type=Path)
    args = parser.parse_args()
    check(args.model,args.out,args.smooth,args.protect_thin,args.clearance,args.route)
