"""Fit three wall images with one front turn followed by one rear turn."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from search import OUT, contact_sheet, depth_audit, metrics, poses, project
from sequence_search import normalize, shifted, target_pools


def find_layers(targets, angles):
    before = np.stack([[np.rot90(mask,turn) for mask,turn in zip(targets,layer_angles)]
                       for layer_angles in angles.T])
    parts = before.all(axis=1)
    observed = np.stack([np.logical_or.reduce([np.rot90(mask,-turn)
                                               for mask,turn in zip(parts,state_angles)])
                         for state_angles in angles])
    return parts,observed


def rank(observed,targets):
    iou = metrics(observed,targets)
    return float(iou.min()),float(iou.mean())


def align(targets,angles,limit,passes):
    offsets = np.zeros((3,2),dtype=int)
    _,observed = find_layers(targets,angles)
    best = rank(observed,targets)
    ref = targets.copy()
    for step in passes:
        for i,mask in enumerate(ref):
            origin = offsets[i].copy()
            for dy,dx in product(range(-limit,limit+1,step),repeat=2):
                motion = origin+[dy,dx]
                trial = targets.copy()
                candidate = shifted(mask,*motion)
                if candidate.sum()!=mask.sum():
                    continue
                trial[i] = candidate
                _,observed = find_layers(trial,angles)
                score = rank(observed,trial)
                if score>best:
                    best = score
                    targets = trial
                    offsets[i] = motion
    return best,targets,offsets


def relief_geometry(masks,n):
    """Emboss the silhouette along the free depth axis of each layer."""
    coords = []
    width = n//3
    for i,mask in enumerate(masks):
        z,x = np.nonzero(mask)
        yy = (i-1)*width
        m = ndimage.distance_transform_edt(mask)
        for row,col in zip(z,x):
            a,b = col-n//2,n//2-row
            lift = int(np.rint(width*.24*np.cos(.085*a+i)*np.sin(.11*b-i)))
            thickness = round(width*.19 + min(width*.17,.95*m[row,col]))
            radius = width//2
            for depth in range(max(-radius,lift-thickness),min(radius,lift+thickness)+1):
                coords.append((a,yy+depth,b))
    return np.asarray(coords,dtype=np.int16)


def search(out,subjects,grid,n,seeds,keep):
    pools = target_pools(subjects,grid,seeds)
    candidates = []
    for chosen in product(*pools):
        files,fits,targets = zip(*chosen)
        targets = np.stack(targets)
        for forward,rear in product((-1,1),repeat=2):
            angles = np.array([[0,0,0],[forward,0,0],[forward,0,rear]])
            parts,found = find_layers(targets,angles)
            if any(mask.sum()<1 for mask in parts[[0,2]]):
                continue
            score = rank(found,targets)
            candidates.append((score,files,fits,angles,targets))
    candidates.sort(key=lambda row:row[0],reverse=True)
    print("direct-turn triples",len(candidates),"initial",candidates[0][0],flush=True)
    finalists = []
    for _,files,fits,angles,targets in candidates[:keep]:
        low,_,shift_low = align(targets,angles,4,[2,1])
        full = np.stack([normalize(file,n,fit) for file,fit in zip(files,fits)])
        for i in range(3):
            moved = shifted(full[i],*np.rint(shift_low[i]*n/grid).astype(int))
            if moved.sum()==full[i].sum():
                full[i] = moved
        score,targets,shift_high = align(full,angles,2,[2,1])
        masks,observed = find_layers(targets,angles)
        if all(mask.any() for mask in masks[[0,2]]):
            finalists.append((score,files,fits,angles,targets,masks,observed,shift_low,shift_high))
    finalists.sort(key=lambda row:row[0],reverse=True)
    score,files,fits,angles,targets,masks,observed,shift_low,shift_high = finalists[0]
    turns = [(1,-1,int(angles[1,0])),(1,1,int(angles[2,2]))]
    points = relief_geometry(masks,n)
    actual = poses(points,n,turns)
    built = np.stack([project(p,n) for p in actual])
    np.testing.assert_array_equal(built,observed)
    depth,audit = depth_audit(points,n)
    out.mkdir(parents=True,exist_ok=True)
    labels = [f.stem for f in files]
    info = dict(n=n,subjects=subjects,labels=labels,source_paths=[str(p.relative_to(OUT)) for p in files],
                moves=turns,checkpoints=[0,1,2],tested=len(candidates),refined=len(finalists),iou=metrics(built,targets).tolist(),
                fit=fits,shift_low=shift_low.tolist(),shift_high=shift_high.tolist(),depth_states=audit)
    np.savez_compressed(out/"relief.npz",points=points,targets=targets,shadows=built,depth_shadows=depth)
    (out/"relief.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    contact_sheet(targets,built,n,labels,out/"relief-targets.png",subjects)
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--subjects",nargs=3,default=["boat","wave","whale"])
    parser.add_argument("--grid",type=int,default=33)
    parser.add_argument("--final-grid",type=int,default=69)
    parser.add_argument("--seeds",nargs="*",type=int,default=[])
    parser.add_argument("--keep",type=int,default=80)
    args = parser.parse_args()
    search(args.out,args.subjects,args.grid,args.final_grid,args.seeds,args.keep)
