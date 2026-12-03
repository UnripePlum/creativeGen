"""Fit the bits of each wall silhouette that distinguish it from other poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from depth_search import relief_geometry
from orbit_search import orbits, shift_bits
from search import contact_sheet, depth_audit, metrics, poses, project


def compatible_forms(route, checkpoints):
    states = np.arange(4096,dtype=np.uint16)
    forms = np.stack([(states>>(4*i))&15 for i in range(3)])
    snapshots = [np.bitwise_or.reduce(forms,axis=0)]
    for axis,layer,sign in route:
        if axis!=1:
            raise ValueError("Orbit optimization requires layer turns around the light axis")
        forms[layer+1] = shift_bits(forms[layer+1],sign)
        snapshots.append(np.bitwise_or.reduce(forms,axis=0))
    wall = np.stack([snapshots[i] for i in checkpoints],axis=1)
    patterns = ((wall[...,None] >> np.arange(4))&1).reshape(len(states),-1).astype(np.float32)
    # Use fewer coincident depth slices if the same wall pattern can be made with less material.
    bias = np.bitwise_count(states)*.0008
    return states,patterns,bias


def quality(actual,targets):
    own = metrics(actual,targets)
    differ = targets.any(axis=0) & ~targets.all(axis=0)
    distinguishing = metrics(actual & differ,targets & differ)
    pairs = np.array([[metrics(a[None],t[None])[0] for t in targets] for a in actual])
    np.fill_diagonal(pairs,-1)
    return dict(iou=own.tolist(), distinguishing_iou=distinguishing.tolist(),
                nearest_competing_margin=(own-pairs.max(axis=1)).tolist())


def list_layers(points,n):
    labels = (points[:,1]+n//2)//(n//3)
    return np.stack([project(points[labels==i],n) for i in range(3)])


def run(model,out,threshold):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as data:
        targets,baseline,original = data["targets"],data["shadows"],data["points"]
    area = orbits(n)
    code,patterns,bias = compatible_forms(spec["moves"],spec["checkpoints"])
    thickness = np.stack([ndimage.distance_transform_edt(mask) for mask in targets])
    thin = 1/np.maximum(1,thickness)
    disagreement = targets.any(axis=0) & ~targets.all(axis=0)
    center_pixels = list_layers(original,n)[:,n//2,n//2]
    baseline_metrics = quality(baseline,targets)
    trace,finalists = [],[]
    for distinct in (.5,1.5,3.,6.,10.):
        for shell in (.0,.75,1.6):
            for spill in (.68,1.,1.38):
                positive = 1+distinct*disagreement+shell*thin
                negative = spill*(1+distinct*disagreement*.72)
                loss = np.where(targets,-positive,negative).reshape(len(targets),-1)
                # Each orbit's choices are independent. Optimize the weighted wall cost exactly.
                active = loss[:,area].transpose(1,0,2).reshape(len(area),-1)
                rank = (active.astype(np.float32)@patterns.T)+bias
                choice = code[rank.argmin(axis=1)]
                layers = np.zeros((3,n*n),dtype=bool)
                for i,layer in enumerate(layers):
                    layer[area] = ((choice[:,None]>>(4*i)) & [1,2,4,8])!=0
                    layer[n*n//2] = center_pixels[i]
                body = relief_geometry(layers.reshape(3,n,n),n)
                states = poses(body,n,spec["moves"])
                actual = np.stack([project(states[i],n) for i in spec["checkpoints"]])
                value = quality(actual,targets)
                entry = dict(distinct=distinct,thin=shell,false_positive=spill,**value)
                trace.append(entry)
                key = (min(value["nearest_competing_margin"]),min(value["distinguishing_iou"]),
                       min(value["iou"]))
                if min(value["iou"])>=threshold:
                    finalists.append((key,entry,body,actual))
    out.mkdir(parents=True,exist_ok=True)
    finalists.sort(key=lambda v:v[0],reverse=True)
    for i,(_,entry,body,actual) in enumerate(finalists[:4]):
        depth,audit = depth_audit(body,n)
        destination = out/f"detail-{i+1}"
        new = dict(spec)
        new.update(iou=entry["iou"],depth_states=audit,detail=entry,baseline_detail=baseline_metrics)
        destination.with_suffix(".json").write_text(json.dumps(new,indent=2),encoding="utf-8")
        np.savez_compressed(destination,points=body,targets=targets,shadows=actual,depth_shadows=depth)
        contact_sheet(targets,actual,n,spec["labels"],destination.with_suffix(".png"),spec["subjects"])
    result = dict(base=baseline_metrics,accepted=len(finalists),winner=finalists[0][1] if finalists else None,
                  trials=trace)
    (out/"detail-search.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="trials"}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--min-iou",type=float,default=.77)
    args = parser.parse_args()
    run(args.model,args.out,args.min_iou)
