"""Remove unwanted wall components and replace the material they were masking elsewhere."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from refine_parts import label_parts
from repair_projection import evaluate, keep_components
from search import coverage, depth_audit, lattice, pixel_ids, poses


def repair(model,out,distance,threshold,allowance,remove_drawn_specks,block_thin_stem=False):
    record = json.loads(model.with_suffix(".json").read_bytes())
    n = record["n"]
    with np.load(model) as source:
        body,targets,baseline = (source[k] for k in ("points","targets","shadows"))
    points = lattice(n)
    sequence = poses(points,n,record["moves"])
    maps = np.stack([pixel_ids(sequence[i],n) for i in record["checkpoints"]])
    blocked = np.stack([shadow & ~keep_components(shadow,threshold)
                        for shadow in baseline])
    if not remove_drawn_specks:
        blocked &= ~targets
    if block_thin_stem:
        wave = record["subjects"].index("wave")
        narrow = baseline[wave] & ~ndimage.binary_opening(baseline[wave],structure=np.ones((1,3),dtype=bool))
        outside = narrow & ~targets[wave]
        blocked[wave] |= ndimage.binary_opening(outside,structure=np.ones((4,1),dtype=bool))
    feasible = ~np.take_along_axis(blocked.reshape(len(blocked),-1),maps,axis=1).any(axis=0)
    occupied = np.zeros(n**3,dtype=bool)
    occupied[np.ravel_multi_index((body+n//2).T,(n,)*3)] = True
    selected = occupied & feasible
    cut = int(occupied.sum()-selected.sum())
    reference = (baseline | targets) & ~blocked
    admissible = reference.copy()
    if allowance:
        admissible = np.stack([ndimage.binary_dilation(mask,iterations=allowance) for mask in reference]) & ~blocked
    per_ray = np.take_along_axis(admissible.reshape(len(admissible),-1),maps,axis=1)
    can_add = feasible & per_ray.all(axis=0) & ~selected
    close = ndimage.distance_transform_edt(~selected.reshape((n,)*3)).ravel()
    can_add &= close<=distance
    wanted = reference.reshape(len(reference),-1)
    original = (baseline & targets).reshape(len(reference),-1)
    preference = 1+original*.35
    proposed = wanted*preference
    cost = (admissible & ~reference).reshape(len(reference),-1)
    union_size = baseline.sum(axis=(1,2)).astype(float)
    hit_weight = np.take_along_axis(proposed,maps,axis=1)/union_size[:,None]
    spill_weight = np.take_along_axis(cost,maps,axis=1)/union_size[:,None]
    initial_cut = coverage(maps,selected,n)
    best = selected.copy()
    start = evaluate(baseline,targets,reference)
    value = evaluate(initial_cut,targets,reference)
    while np.any(can_add):
        already = coverage(maps,selected,n).reshape(len(reference),-1)
        missing = ~np.take_along_axis(already,maps,axis=1)
        score = (missing*(hit_weight-spill_weight*.86)).sum(axis=0)
        score -= close*.00016
        score[~can_add] = -1
        i = int(score.argmax())
        if score[i]<=0:
            break
        selected[i] = True
        can_add[i] = False
        checked = coverage(maps,selected,n)
        new = evaluate(checked,targets,reference)
        if new["score"]>value["score"]:
            best,value = selected.copy(),new
        if np.count_nonzero(selected)>int(occupied.sum())+500:
            break
    sculpture = points[best]
    seen = coverage(maps,best,n)
    assert not np.any(seen & blocked)
    projected,audit = depth_audit(sculpture,n)
    details = dict(reference=start,result=value,removed_rays=blocked.sum(axis=(1,2)).tolist(),
                   cut_voxels=cut,added_voxels=int(np.count_nonzero(best & ~occupied)),
                   max_distance=distance,extent=allowance,tiny_component_limit=threshold,
                   remove_drawn_specks=remove_drawn_specks,block_thin_stem=block_thin_stem)
    record.update(iou=value["iou"],depth_states=audit,voxels=len(sculpture),
                  components=len(label_parts(sculpture,n)),ray_repair=details)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=sculpture,targets=targets,shadows=seen,depth_shadows=projected,
                        banned_rays=blocked)
    print(json.dumps(details),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--distance",type=float,default=3.2)
    parser.add_argument("--threshold",type=int,default=16)
    parser.add_argument("--allowance",type=int,default=0)
    parser.add_argument("--remove-drawn-specks",action="store_true")
    parser.add_argument("--block-thin-stem",action="store_true")
    args = parser.parse_args()
    repair(args.model,args.out,args.distance,args.threshold,args.allowance,args.remove_drawn_specks,args.block_thin_stem)
