"""Fit and verify geometry with perturbed rays and a finite-distance light."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from optimize import neighbors
from search import depth_audit, lattice, metrics, poses


TRAIN = [(0.,0.,0.),(2.4,0.,0.),(-2.4,0.,0.),(0.,2.4,0.),(0.,-2.4,0.),(0.,0.,12.)]
TEST = [(2.9,2.9,0.),(-2.9,2.9,0.),(2.9,-2.9,0.),(-2.9,-2.9,0.),
        (4.0,0.,0.),(0.,-4.,0.),(0.,0.,8.),(0.,0.,6.)]


def ray_pixels(points,n,ray):
    dx,dz,distance = ray
    slopes = np.tan(np.deg2rad([dx,dz]))
    screen = points[:,[0,2]]-points[:,1,None]*slopes[None,:]
    if distance:
        screen *= (distance*n)/(distance*n+points[:,1,None])
    xy = np.rint(screen).astype(np.int32)
    ids = (n//2-xy[:,1])*n+(n//2+xy[:,0])
    # All outside samples map to a dedicated pixel so the frame cannot wrap.
    ids[np.any(np.abs(xy)>n//2,axis=1)] = n*n
    return ids


def views(course,checkpoints,n,ray_list):
    return np.stack([ray_pixels(course[i],n,r) for r in ray_list for i in checkpoints])


def evaluate_geometry(ids,enabled,targets,n):
    masks = np.zeros((len(ids),n*n+1),dtype=bool)
    np.put_along_axis(masks,ids[:,enabled],True,axis=1)
    masks = masks[:,:-1].reshape((-1,n,n))
    quality = metrics(masks,np.tile(targets,(len(masks)//len(targets),1,1))).reshape(-1,len(targets))
    return quality,masks


def split_summary(values):
    return dict(nominal=values[0].tolist(),train_min=float(values[1:len(TRAIN)].min()),
                test_min=float(values[len(TRAIN):].min()),test_mean=float(values[len(TRAIN):].mean()),
                test_iou=values[len(TRAIN):].tolist())


def robust(path,out,steps,rate,ray_weight):
    info = json.loads(path.with_suffix(".json").read_bytes())
    with np.load(path) as data:
        before,targets = data["points"],data["targets"]
    n = info["n"]
    checkpoints = info["checkpoints"]
    full = lattice(n)
    course = poses(full,n,info["moves"])
    projections = views(course,checkpoints,n,TRAIN+TEST)
    anchor = len(checkpoints)
    allowed = np.pad(targets.reshape(anchor,-1),((0,0),(0,1)))
    inside = np.zeros(n**3,dtype=bool)
    inside[np.ravel_multi_index((before+n//2).T,(n,)*3)] = True
    scope = (np.take_along_axis(allowed,projections[:anchor],axis=1).sum(axis=0)>=anchor-1)|inside
    sample = full[scope]
    ids = projections[:,scope]
    train_ids = torch.from_numpy(ids[:len(TRAIN)*anchor]).to("cuda",dtype=torch.long)
    layout = torch.from_numpy(np.tile(allowed,(len(TRAIN),1))).to("cuda",dtype=torch.float32)
    first,last = [torch.from_numpy(v).to("cuda",dtype=torch.long) for v in neighbors(sample,n)]
    logits = torch.nn.Parameter(torch.where(torch.from_numpy(inside[scope]).cuda(),1.25,-7.5))
    fitter = torch.optim.Adam([logits],lr=rate)
    starting = inside[scope]
    original,baseline_masks = evaluate_geometry(ids,starting,targets,n)
    selected = starting.copy()
    peak = original.copy()
    floor = original[0]-.025
    anchor_min = float(original[0].min())
    log = []

    def rank(quality):
        train = quality[1:len(TRAIN)]
        return float(train.mean()+.50*train.min()+.60*quality[0].mean())

    for iteration in range(1,steps+1):
        density = F.softplus(logits)
        accum = torch.zeros_like(layout).scatter_add_(1,train_ids,density.expand_as(train_ids))
        visible = -torch.expm1(-accum)
        hit = (visible*layout).sum(dim=1)
        union = layout.sum(dim=1)+(visible*(1-layout)).sum(dim=1)
        iou = (hit/union).reshape(len(TRAIN),anchor)
        smoothness = (logits[first].sigmoid()-logits[last].sigmoid()).abs().mean()
        train = iou[1:]
        loss = 1-iou[0].mean()+.6*(1-iou[0].min())+ray_weight*(1-train.mean()+.45*(1-train.min()))+.16*smoothness
        fitter.zero_grad(set_to_none=True)
        loss.backward()
        fitter.step()
        if iteration%100==0 or iteration==steps:
            weight = logits.detach().cpu().numpy()
            for cutoff in (-1.6,-1.,-.5,0.,.5,1.,1.7):
                trial = weight>=cutoff
                now,_ = evaluate_geometry(ids[:len(TRAIN)*anchor],trial,targets,n)
                if now[0].min()<anchor_min-.017 or np.any(now[0]<floor) or rank(now)<=rank(peak):
                    continue
                peak,_ = evaluate_geometry(ids,trial,targets,n)
                selected = trial
            log.append(dict(step=iteration,loss=float(loss.detach()),nominal=peak[0].tolist(),
                            train_min=float(peak[1:len(TRAIN)].min())))
            print(log[-1],flush=True)
    improved,masks = evaluate_geometry(ids,selected,targets,n)
    geometry = sample[selected]
    deep,audit = depth_audit(geometry,n)
    record = dict(train=TRAIN,test=TEST,baseline=split_summary(original),robust=split_summary(improved),
                  trace=log,ray_weight=ray_weight)
    info.update(iou=improved[0].tolist(),voxels=len(geometry),depth_states=audit,beam_robustness=record)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=geometry,targets=targets,shadows=masks[:anchor],depth_shadows=deep,
                        robustness_before=baseline_masks,robustness_after=masks)
    print(json.dumps({k:v for k,v in record.items() if k!="trace"}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--rate",type=float,default=.08)
    parser.add_argument("--ray-weight",type=float,default=.70)
    args = parser.parse_args()
    robust(args.model,args.out,args.steps,args.rate,args.ray_weight)
