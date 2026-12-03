"""Measure how much stray material can be removed while retaining the projected motifs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from search import depth_audit, metrics, poses, project


def label_parts(points,n):
    volume = np.zeros((n,n,n),dtype=bool)
    volume[tuple((points+n//2).T)] = True
    slot = n//3
    components = []
    shape = ndimage.generate_binary_structure(3,1)
    for x in range(0,n,slot):
        for y in range(0,n,slot):
            for z in range(0,n,slot):
                piece = volume[x:x+slot,y:y+slot,z:z+slot]
                labels,count = ndimage.label(piece,shape)
                sizes = np.bincount(labels.ravel(),minlength=count+1)
                offsets = np.array([x,y,z])-n//2
                fragment = [np.column_stack(np.nonzero(labels==i))+offsets for i in range(1,count+1)]
                components.extend((local,sizes[i+1]) for i,local in enumerate(fragment))
    return components


def refine(path,output):
    spec = json.loads(path.with_suffix(".json").read_bytes())
    n = spec["n"]
    data = np.load(path)
    points,targets = data["points"],data["targets"]
    components = label_parts(points,n)
    baseline = min(spec["iou"])
    candidates = []
    for limit in (1,2,4,8,12,20,36,64,100):
        allowed = [p for p,size in components if size>=limit]
        if not allowed:
            break
        geometry = np.concatenate(allowed).astype(np.int16)
        placed = poses(geometry,n,spec["moves"])
        shadows = np.stack([project(placed[i],n) for i in spec["checkpoints"]])
        iou = metrics(shadows, targets).tolist()
        print(limit, len(allowed), len(geometry), iou,flush=True)
        candidates.append((limit,allowed,geometry,shadows,iou))
    passed = [r for r in candidates if min(r[-1])>=baseline-.022]
    limit,allowed,geometry,shadows,iou = passed[-1]
    masks,audit = depth_audit(geometry,n)
    spec.update(iou=iou, voxels=len(geometry), min_component_size=limit,
                components=len(allowed),depth_states=audit,
                cleanup=[dict(limit=r[0],components=len(r[1]),voxels=len(r[2]),iou=r[-1]) for r in candidates])
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,points=geometry,targets=targets,shadows=shadows,depth_shadows=masks)
    output.with_suffix(".json").write_text(json.dumps(spec,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    refine(args.model,args.output)
