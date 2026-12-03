"""Fit several intermediate shadows as well as the discrete layer poses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage

from optimize import hard_shadows, neighbors
from search import depth_audit, lattice, layer_mask, metrics, pixel_ids, poses, rotate


TRAIN_ANGLES = (.20, .47, .72)
HELD_ANGLES = (.13, .31, .39, .55, .63, .84, .92)


def continuous(points,n,turn,time):
    axis,layer,sign = turn
    result = points.astype(np.float32)
    active = layer_mask(points,n,axis,layer)
    result[active] = rotate(result[active],axis,sign*time*np.pi/2)
    return result


def ray_map(points,n):
    xy = np.stack((n//2+points[:,0],n//2-points[:,2]),axis=1)
    head = np.floor(xy).astype(np.int32)
    delta = xy-head
    ids,weights = [],[]
    for x,y in ((0,0),(0,1),(1,0),(1,1)):
        cell = head+[x,y]
        visible = ((cell>=0)&(cell<n)).all(axis=1)
        ids.append(np.where(visible,cell[:,1]*n+cell[:,0],n*n))
        weights.append(np.where(x,delta[:,0],1-delta[:,0])*np.where(y,delta[:,1],1-delta[:,1]))
    return np.concatenate(ids),np.concatenate(weights).astype(np.float32)


def suggested_path(targets,ts):
    one,two = targets[:2]
    signed = [ndimage.distance_transform_edt(mask)-ndimage.distance_transform_edt(~mask) for mask in (one,two)]
    results = []
    for moment in ts:
        alpha = (1-moment)*signed[0]+moment*signed[1]
        size = (1-moment)*one.sum()+moment*two.sum()
        offset = np.quantile(alpha,1-size/alpha.size)
        results.append(alpha>=offset)
    return np.stack(results)


def inspect_motion(geometry,n,turn,holdout,target):
    observed,count = [],[]
    for moment in holdout:
        at = continuous(geometry,n,turn,moment)
        ids,weights = ray_map(at,n)
        projected = np.bincount(ids,weights,minlength=n*n+1)[:n*n].reshape(n,n)>=.50
        observed.append(projected)
        tags,_ = ndimage.label(projected,np.ones((3,3),dtype=bool))
        group = np.bincount(tags.ravel())[1:]
        count.append(int(group[group<=12].sum()))
    pictures = np.stack(observed)
    return dict(iou=metrics(pictures,target).tolist(),speck_pixels=count),pictures


def fit(model,out,rate,strength,steps,device,guide_file=None,guide_arm="contour"):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    with np.load(model) as data:
        geometry,targets = data["points"],data["targets"]
    path,checkpoints = info["moves"],info["checkpoints"]
    if checkpoints[1]!=1:
        raise ValueError("The first two targets must straddle a single quarter turn")
    full = lattice(n)
    travel = poses(full,n,path)
    anchor_ids = np.stack([pixel_ids(travel[hold],n) for hold in checkpoints])
    during, holdout = TRAIN_ANGLES, HELD_ANGLES
    intermediate = suggested_path(targets,during)
    intermediate_test = suggested_path(targets,holdout)
    test_targets = {"contour": intermediate_test}
    if guide_file:
        with np.load(guide_file) as guides:
            np.testing.assert_array_equal(guides["training_angles"], during)
            np.testing.assert_array_equal(guides["test_angles"], holdout)
            np.testing.assert_array_equal(guides["target_endpoints"], targets[:2])
            if guide_arm != "contour":
                intermediate = guides[f"train_{guide_arm}"]
            test_targets["generated"] = guides["test_consensus"]
    local = np.take_along_axis(targets.reshape(len(targets),-1),anchor_ids,axis=1)
    initial = np.zeros(n**3,dtype=bool)
    initial[np.ravel_multi_index((geometry+n//2).T,(n,)*3)] = True
    support = (local.sum(axis=0)>=len(checkpoints)-1)|initial
    sample = full[support]
    ids = torch.from_numpy(anchor_ids[:,support]).to(device,dtype=torch.long)
    pairs = [ray_map(continuous(sample,n,path[0],t),n) for t in during]
    warped_ids = torch.from_numpy(np.stack([row[0] for row in pairs])).to(device,dtype=torch.long)
    cover = torch.from_numpy(np.stack([row[1] for row in pairs])).to(device)
    aim = torch.from_numpy(targets.reshape(len(targets),-1)).to(device,dtype=torch.float32)
    desired = torch.from_numpy(intermediate.reshape(len(during),-1)).to(device,dtype=torch.float32)
    left,right = [torch.from_numpy(v).to(device,dtype=torch.long) for v in neighbors(sample,n)]
    weight = torch.nn.Parameter(torch.where(torch.from_numpy(initial[support]).to(device),1.6,-7.7))
    optimizer = torch.optim.Adam([weight],lr=rate)
    start = hard_shadows(geometry,n,path,checkpoints)
    baseline_iou = metrics(start,targets)
    baseline,base_images = inspect_motion(geometry,n,path[0],holdout,intermediate_test)
    fitted_start,_ = inspect_motion(geometry,n,path[0],during,intermediate)
    chosen = (float(baseline_iou.min()+strength*np.mean(fitted_start["iou"])), geometry,start,baseline,base_images)

    def soft_iou(a,b):
        return (a*b).sum(dim=1)/(a+b-a*b).sum(dim=1)

    learned = []
    for step in range(1,steps+1):
        density = F.softplus(weight)
        pinned = torch.zeros_like(aim).scatter_add_(1,ids,density.expand_as(ids))
        phi = -torch.expm1(-pinned)
        splat = cover*density.repeat(4)[None]
        in_motion = torch.zeros((len(during),n*n+1),device=device).scatter_add_(1,warped_ids,splat)[:,:-1]
        curl = -torch.expm1(-in_motion)
        anchor_cost = 1-soft_iou(phi,aim)
        motion_cost = 1-soft_iou(curl,desired)
        tv = (weight[left].sigmoid()-weight[right].sigmoid()).abs().mean()
        loss = anchor_cost.mean()+.53*anchor_cost.max()+strength*motion_cost.mean()+.11*tv
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step%60==0 or step==steps:
            probabilities = weight.detach().cpu().numpy()
            for cut in (-1.4,-.75,-.2,.30,.8,1.3,1.8):
                points = sample[probabilities>=cut]
                if not len(points):
                    continue
                shadow = hard_shadows(points,n,path,checkpoints)
                anchor = metrics(shadow,targets)
                if np.any(anchor<baseline_iou-.018):
                    continue
                tryout,images = inspect_motion(points,n,path[0],during,intermediate)
                weighted = float(anchor.min()+strength*np.mean(tryout["iou"]))
                if weighted>chosen[0]:
                    result,after = inspect_motion(points,n,path[0],holdout,intermediate_test)
                    chosen = (weighted,points,shadow,result,after)
            tick = dict(step=step,loss=float(loss.detach()),anchor_iou=metrics(chosen[2],targets).tolist(),
                        mid_validation_iou=chosen[3]["iou"])
            learned.append(tick)
            print(tick,flush=True)
    _,points,seen,result,after = chosen
    masks,audit = depth_audit(points,n)
    alternate = {name: {"baseline": inspect_motion(geometry,n,path[0],holdout,images)[0],
                        "optimized": inspect_motion(points,n,path[0],holdout,images)[0]}
                 for name,images in test_targets.items()}
    note = dict(strength=strength,guide_arm=guide_arm,training_angles=(90*np.array(during)).tolist(),
                held_out_angles=(90*np.array(holdout)).tolist(),baseline=baseline,optimized=result,
                holdout_sources=alternate,steps=steps,device=device,trace=learned)
    info.update(iou=metrics(seen,targets).tolist(),depth_states=audit,motion_fit=note)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=points,targets=targets,shadows=seen,depth_shadows=masks,
                        guidance=intermediate_test,baseline_motion=base_images,optimized_motion=after)
    print(json.dumps({k:v for k,v in note.items() if k!="trace"}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=720)
    p.add_argument("--rate",type=float,default=.075)
    p.add_argument("--weight",type=float,default=.33)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--guides",type=Path)
    p.add_argument("--guide-arm",choices=("contour","direct","projected"),default="contour")
    a = p.parse_args()
    if a.device=="cpu":
        torch.set_num_threads(3)
    if a.guide_arm != "contour" and a.guides is None:
        p.error("--guides is required for generated intermediate masks")
    fit(a.model,a.out,a.rate,a.weight,a.steps,a.device,a.guides,a.guide_arm)
