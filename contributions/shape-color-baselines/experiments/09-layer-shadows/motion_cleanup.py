"""Trim loose fragments that appear during the first quarter-turn."""

import argparse
import json
from pathlib import Path

import numpy as np

from motion_fit import inspect_motion, suggested_path
from optimize import hard_shadows
from refine_parts import label_parts
from search import depth_audit, metrics


def clean(model,out):
    metadata = json.loads(model.with_suffix(".json").read_bytes())
    n = metadata["n"]
    with np.load(model) as archive:
        geometry,targets = archive["points"],archive["targets"]
    route,anchors = metadata["moves"],metadata["checkpoints"]
    during = np.array(metadata["motion_fit"]["training_angles"])/90
    test = np.array(metadata["motion_fit"]["held_out_angles"])/90
    office = suggested_path(targets,during)
    held = suggested_path(targets,test)
    original = metrics(hard_shadows(geometry,n,route,anchors),targets)
    raw,_ = inspect_motion(geometry,n,route[0],during,office)
    previous,_ = inspect_motion(geometry,n,route[0],test,held)
    groups = sorted(label_parts(geometry,n),key=lambda q:q[1])
    active = np.ones(len(groups),dtype=bool)
    removed = 0
    rank = lambda r:float(np.mean(r["iou"]))-.004*np.mean(r["speck_pixels"])
    record = raw
    for i,(_,count) in enumerate(groups):
        if count>34:
            break
        active[i] = False
        proposal = np.concatenate([part for (part,_),keep in zip(groups,active) if keep]).astype(np.int16)
        anchor = metrics(hard_shadows(proposal,n,route,anchors),targets)
        measured,_ = inspect_motion(proposal,n,route[0],during,office)
        if np.all(anchor>=original-.009) and rank(measured)>=rank(record)-.0005:
            record,geometry = measured,proposal
            removed += 1
        else:
            active[i] = True
    walls = hard_shadows(geometry,n,route,anchors)
    depth,audit = depth_audit(geometry,n)
    after,shadows = inspect_motion(geometry,n,route[0],test,held)
    metadata.update(iou=metrics(walls,targets).tolist(),depth_states=audit,motion_cleanup=dict(
        groups_before=len(groups),groups_after=len(groups)-removed,training_before=raw,training_after=record,
        validation_before=previous,validation_after=after))
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=geometry,targets=targets,shadows=walls,depth_shadows=depth,
                        motion=shadows,motion_reference=held)
    print(json.dumps(metadata["motion_cleanup"]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    clean(a.model,a.out)
