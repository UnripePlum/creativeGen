"""Greedily remove loose 3D fragments by evaluating all three named wall poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from refine_parts import label_parts
from search import depth_audit, metrics, poses, project


def quality(shadows,targets):
    iou = metrics(shadows,targets)
    geometry = np.sum(iou)
    for shadow,target in zip(shadows,targets):
        labels,n = ndimage.label(shadow, np.ones((3,3),dtype=bool))
        sizes = np.bincount(labels.ravel(),minlength=n+1)
        if n>1:
            core = sizes[1:].argmax()+1
            stray = shadow & (labels!=core) & ~target
            geometry -= np.count_nonzero(stray)/max(1,target.sum())*1.5
    return geometry


def clean(path,output,loss):
    info = json.loads(path.with_suffix(".json").read_bytes())
    with np.load(path) as data:
        points,targets = data["points"],data["targets"]
    n = info["n"]
    components = sorted(label_parts(points,n),key=lambda row: row[1])
    accepted = np.ones(len(components),dtype=bool)
    min_expected = min(info["iou"])-loss

    def evaluate(accepted):
        geometry = np.concatenate([p for (p,_),allow in zip(components,accepted) if allow]).astype(np.int16)
        states = poses(geometry,n,info["moves"])
        shadows = np.stack([project(states[i],n) for i in info["checkpoints"]])
        return geometry,shadows

    geometry,shadows = evaluate(accepted)
    value = quality(shadows,targets)
    count = accepted.sum()
    for i,(fragment,size) in enumerate(components):
        if size>36 or count<=18:
            break
        accepted[i] = False
        proposed,new_shadows = evaluate(accepted)
        score = quality(new_shadows,targets)
        # A small rendering cost for each detached fragment, with a per-view floor.
        if score >= value-.011 and min(metrics(new_shadows,targets))>=min_expected:
            count -= 1
            geometry,shadows,value = proposed,new_shadows,score
        else:
            accepted[i] = True

    depth,audit = depth_audit(geometry,n)
    info.update(iou=metrics(shadows,targets).tolist(), voxels=len(geometry), component_before=len(components),
                component_after=int(accepted.sum()), allowed_iou_loss=loss, depth_states=audit)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    np.savez_compressed(output,points=geometry,targets=targets,shadows=shadows,depth_shadows=depth)
    print(info["component_before"],"->",info["component_after"],info["iou"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--loss",type=float,default=.05)
    args = parser.parse_args()
    clean(args.model,args.output,args.loss)
