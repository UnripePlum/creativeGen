"""Tune one fixed optical direction after meshing, across all named poses."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from continuous import volume_surface
from render import e04, transform
from search import layer_mask, metrics, rotate


def named_surfaces(model,smooth,protect_thin,clearance=.11):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as arrays:
        geometry, targets, expected = (arrays[key] for key in ("points", "targets", "shadows"))
    mesh, normals, _, cells = volume_surface(geometry,n,clearance,smooth,protect_thin=protect_thin)
    states = []
    for i in range(len(spec["moves"])+1):
        if i in spec["checkpoints"]:
            states.append(mesh.reshape(-1,3))
        if i < len(spec["moves"]):
            axis, slab, sign = spec["moves"][i]
            keep = layer_mask(cells,n,axis,slab)
            angle = sign*np.pi/2
            mesh,normals = transform(mesh,normals,keep,axis,angle)
            cells[keep] = np.rint(rotate(cells[keep],axis,angle)).astype(cells.dtype)
    return n, states, targets, expected


def wall(n, states, inclination):
    x_slope, z_slope = np.tan(np.deg2rad(inclination))
    step = 10 if n <= 51 else 8
    x0, z0 = -.86*n, .86*n
    size = round(1.72*n*step)+1
    x = np.arange(n)-n//2
    columns = np.rint((x-x0)*step).astype(int)
    rows = np.rint((z0+x)*step).astype(int)
    faces = np.arange(len(states[0]),dtype=np.int32).reshape(-1,4)
    tri = faces[:,[0,1,2,0,2,3]].reshape(-1,3)
    output = []
    for shape in states:
        xx, yy, zz = shape.T
        points = np.stack(((xx-yy*x_slope-x0)*step, (z0-zz+yy*z_slope)*step, yy),axis=1)
        depth, _ = e04.rasterize(points,tri,size,size)
        output.append(np.isfinite(depth[np.ix_(rows,columns)]))
    return np.stack(output)


def detached_pixels(shadows):
    sizes = []
    for sample in shadows:
        labels,_ = ndimage.label(sample,np.ones((3,3),dtype=bool))
        counts = np.bincount(labels.ravel())[1:]
        sizes.append(int(counts[counts<12].sum()))
    return sizes


def search(model,out,smooth,protect_thin,clearance=.11,dense=False):
    n, surfaces, targets, expected = named_surfaces(model,smooth,protect_thin,clearance)
    candidates = [(0.,0.),(.70,.58),(.75,.65)]
    candidates.extend(product((-1.1,-.7,-.35,.35,.7,1.1),repeat=2))
    if dense:
        candidates=[(.65,.55),*candidates,*product(np.linspace(-3.4,3.4,11),repeat=2)]
    samples = []
    def compare(directions):
        for yaw,pitch in directions:
            shadow = wall(n,surfaces,(yaw,pitch))
            match = metrics(shadow,targets)
            grid_match = metrics(shadow,expected)
            specks = detached_pixels(shadow)
            score = float(.68*match.min()+.32*match.mean()-.00065*sum(specks))
            samples.append(dict(yaw=float(yaw),pitch=float(pitch),target=match.tolist(),grid=grid_match.tolist(),
                                speck_pixels=specks,score=score))

    compare(candidates)
    if dense:
        best=sorted(samples,key=lambda row:row['score'],reverse=True)[:3]
        offsets=list(product((-.24,-.12,0.,.12,.24),repeat=2))
        compare({(row['yaw']+a,row['pitch']+b) for row in best for a,b in offsets})
    candidate = max(samples,key=lambda row:row["score"])
    report = dict(smooth=smooth,protect_thin=protect_thin,tests=len(samples),best=candidate,baseline=samples[:3],
                  candidates=samples)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="candidates"}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--smooth",type=float,default=.42)
    parser.add_argument("--protect-thin",action="store_true")
    parser.add_argument("--clearance",type=float,default=.11)
    parser.add_argument("--dense",action="store_true")
    args = parser.parse_args()
    search(args.model,args.out,args.smooth,args.protect_thin,args.clearance,args.dense)
