"""Add one independent wall target while preserving three front-wall silhouettes."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from search import coverage, depth_audit, fit_exact, fit_relaxed_incremental, lattice, metrics, pixel_ids, poses
from sequence_search import shifted, target_pools


def side_ids(points,n):
    return (n//2-points[:,2].astype(np.int32))*n+(points[:,1]+n//2)


def dual(model,out,subject,seeds,max_search):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as data:
        original,reference = data["targets"],data["shadows"]
    full = lattice(n)
    states = poses(full,n,info["moves"])
    front = np.stack([pixel_ids(states[i],n) for i in info["checkpoints"]])
    samples = []
    pool, = target_pools([subject],n,seeds)
    for position in info["checkpoints"]:
        indexes = np.concatenate((front,side_ids(states[position],n)[None]))
        unique,reverse = np.unique(indexes.T,axis=0,return_inverse=True)
        patterns = unique.T.copy()
        for path,fit,mask in pool:
            for y,x in product(range(-6,7,3),repeat=2):
                goal = shifted(mask,y,x)
                if goal.sum()!=mask.sum():
                    continue
                combined = np.concatenate((original,goal[None]))
                keep,wall,allowed = fit_exact(patterns,combined,n)
                score = metrics(wall,combined)
                samples.append((float(score.min()),float(score.mean()),position,path,fit,(y,x),combined))
    samples.sort(key=lambda r:r[:2],reverse=True)
    winners = []
    for _,_,position,path,fit,offset,combined in samples[:max_search]:
        indexes = np.concatenate((front,side_ids(states[position],n)[None]))
        unique,reverse = np.unique(indexes.T,axis=0,return_inverse=True)
        patterns = unique.T.copy()
        keep,wall,allowed = fit_exact(patterns,combined,n)
        for limit in (0,.04,.09,.15):
            choice = keep if not limit else fit_relaxed_incremental(patterns,allowed,keep.copy(),combined,n,limit)
            wall = coverage(patterns,choice,n)
            values = metrics(wall,combined)
            gain = float(values.min()),float(values.mean())
            winners.append((gain,full[choice[reverse]],combined,wall,position,path,fit,offset,limit,values))
    winners.sort(key=lambda r:r[0],reverse=True)
    score,body,combined,wall,position,path,fit,offset,limit,values = winners[0]
    final = poses(body,n,info["moves"])
    resolved = side_ids(final[position],n)
    np.testing.assert_array_equal(np.bincount(resolved,minlength=n*n).reshape(n,n)>0,wall[-1])
    stack,audit = depth_audit(body,n)
    description = dict(info)
    description.update(iou=values[:3].tolist(),depth_states=audit,side_subject=subject,side_pose=position,
                       side_input=str(path),side_fit=fit,side_offset=offset,side_iou=float(values[-1]),
                       dual_trials=len(samples),dual_final_fits=len(winners),dual_budget=limit,
                       original_front_match=metrics(wall[:3],reference).tolist())
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(description,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=body,targets=combined[:3],shadows=wall[:3],depth_shadows=stack,
                        side_target=combined[-1],side_shadow=wall[-1])
    print(json.dumps(dict(front=values[:3].tolist(),side=float(values[-1]),pose=position,
                          label=path.stem,planes=2,coarse_trials=len(samples),fine_trials=len(winners))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--subject",required=True)
    p.add_argument("--seeds",type=int,nargs="*",default=[])
    p.add_argument("--max-search",type=int,default=14)
    a = p.parse_args()
    dual(a.model,a.out,a.subject,a.seeds,a.max_search)
