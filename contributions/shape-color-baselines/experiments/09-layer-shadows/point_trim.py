"""Trim physically disconnected fragments against the near-light targets."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from point_fit import map_points, spot
from refine_parts import label_parts
from search import depth_audit, metrics, poses, project


def specks(images):
    sizes = []
    for mask in images:
        labels,_ = ndimage.label(mask,np.ones((3,3),dtype=bool))
        area = np.bincount(labels.ravel())[1:]
        sizes.append(int(area[area<16].sum()))
    return sizes


def clean(model,out):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    point = "point_fit" in info
    optics = info["point_fit" if point else "directional_fit"]
    distance = optics["distance"]
    angle = optics.get("tilt",(0.,0.))
    with np.load(model) as data:
        initial,targets = data["points"],data["targets"]
    parts = label_parts(initial,n)
    points = np.concatenate([p for p,_ in parts])
    volumes = np.repeat([length for _,length in parts],[length for _,length in parts])
    course = poses(points,n,info["moves"])
    rays = [map_points(course[i],n,distance,"box",angle) for i in info["checkpoints"]]
    trials = []
    variants = {}
    for limit in (1,2,4,6,9,13,20,28,44,64,90):
        keep = volumes >= limit
        if not np.any(keep):
            break
        observed = spot(n,rays,keep)
        accuracy = metrics(observed,targets)
        lost = specks(observed)
        groups = int(sum(length>=limit for _,length in parts))
        record = dict(min_volume=limit,components=groups,voxels=int(keep.sum()),target_iou=accuracy.tolist(),
                      stray_shadow_pixels=lost)
        trials.append(record)
        value = .8*accuracy.min()+.2*accuracy.mean()-.00125*sum(lost)
        variants[limit]=(value,points[keep],observed,record)
    allowed = [v for v in variants.values() if min(v[-1]["target_iou"])>=min(trials[0]["target_iou"])-.055]
    chosen = [max(allowed,key=lambda row:row[0]),allowed[-1]]
    clamp = chosen[-1][-1]["min_volume"]
    compact = volumes>=clamp
    detached = []
    for mask,target in zip(chosen[-1][2],targets):
        labels,_ = ndimage.label(mask,np.ones((3,3),dtype=bool))
        area = np.bincount(labels.ravel())
        detached.append((area[labels]<16)&mask&~target)
    banned = np.pad(np.stack(detached).reshape(len(rays),-1),((0,0),(0,1)))
    masked = np.stack([banned[j,ids].reshape(-1,len(points)).any(axis=0) for j,(ids,_) in enumerate(rays)]).any(axis=0)
    clipped = compact&~masked
    if clipped.any():
        shadow = spot(n,rays,clipped)
        detail = dict(min_volume=clamp,components=len(label_parts(points[clipped],n)),voxels=int(clipped.sum()),
                      target_iou=metrics(shadow,targets).tolist(),stray_shadow_pixels=specks(shadow),
                      culled_voxels=int(compact.sum()-clipped.sum()))
        chosen.append((0.,points[clipped],shadow,detail))
    out.mkdir(parents=True,exist_ok=True)
    for label,(_,geometry,light_view,record) in zip(("balanced","compact","clipped"),chosen):
        checked = poses(geometry,n,info["moves"])
        orthographic = np.stack([project(checked[i],n) for i in info["checkpoints"]])
        states,detail = depth_audit(geometry,n)
        meta = dict(info,light_cleanup=record,depth_states=detail)
        meta["point_iou" if point else "directional_iou"] = record["target_iou"]
        prefix = out/label
        prefix.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        named = "point_shadows" if point else "directional_shadows"
        np.savez_compressed(prefix,points=geometry,targets=targets,shadows=orthographic,
                            depth_shadows=states,**{named:light_view})
    summary = dict(trials=trials,balanced=chosen[0][-1],compact=chosen[1][-1])
    if len(chosen)>2:
        summary["clipped"] = chosen[2][-1]
    (out/"comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k!="trials"}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    clean(args.model,args.out)
