"""Refit the same shadow choreography for one near point light."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from motion_fit import ray_map
from optimize import neighbors
from search import depth_audit, lattice, metrics, pixel_ids, poses, project


def map_points(points,n,distance,scheme,tilt=(0.,0.)):
    slopes = np.tan(np.deg2rad(tilt))
    spread = points.astype(np.float32)
    spread[:,[0,2]] -= points[:,1,None]*slopes
    if distance:
        distances = n*distance/(n*distance+points[:,1])
        spread[:,[0,2]] *= distances[:,None]
    if scheme == "splat":
        return ray_map(spread,n)

    # At each anchored pose the voxel boxes are axis-aligned. Intersect each
    # nearby pixel's ray with the box rather than blurring its center outwards.
    cell = np.rint(spread[:,[0,2]]).astype(np.int32)
    ids,weights = [],[]
    radius = .49
    plane = n*distance
    for a,b in ((a,b) for a in (-1,0,1) for b in (-1,0,1)):
        incident = cell+[a,b]
        intervals = []
        for direction,position,slope in zip(incident.T,points[:,[0,2]].T,slopes):
            travel = slope + (direction/plane if plane else np.zeros_like(direction))
            through = np.abs(travel) < 1e-12
            safe = np.where(through,1,travel)
            low = (position-radius-direction)/safe
            high = (position+radius-direction)/safe
            lower,upper = np.minimum(low,high),np.maximum(low,high)
            allowed = (~through) | (np.abs(position-direction)<radius)
            intervals.append((np.where(through,-np.inf,lower),
                              np.where(through,np.where(allowed,np.inf,-np.inf),upper)))
        start = np.maximum.reduce((points[:,1]-radius,intervals[0][0],intervals[1][0]))
        stop = np.minimum.reduce((points[:,1]+radius,intervals[0][1],intervals[1][1]))
        valid = (stop>=start)&(np.abs(incident)<=n//2).all(axis=1)
        x,z = incident.T
        index = (n//2-z)*n+n//2+x
        ids.append(np.where(valid,index,n*n))
        weights.append(valid.astype(np.float32))
    return np.concatenate(ids),np.concatenate(weights)


def spot(n,pairs,enabled):
    wider = np.tile(enabled,len(pairs[0][0])//len(enabled))
    planes = [np.bincount(ids[wider],weights[wider],minlength=n*n+1)[:n*n].reshape(n,n)
              for ids,weights in pairs]
    return np.stack(planes)>=.50


def fit(model,out,distance,steps,device,scheme,tilt,layer_prior=None,prior_weight=0.):
    info = json.loads(model.with_suffix(".json").read_bytes())
    n = info["n"]
    if distance and distance < 2:
        raise ValueError("The source is at least two sculpture widths away")
    with np.load(model) as data:
        original,targets = data["points"],data["targets"]
    anchors = info["checkpoints"]
    full = lattice(n)
    course = poses(full,n,info["moves"])
    target_support = np.pad(np.stack([ndimage.binary_dilation(mask,iterations=2) for mask in targets]).reshape(len(anchors),-1),
                            ((0,0),(0,1)))
    visible = []
    for row,anchor in enumerate(anchors):
        ids,weights = map_points(course[anchor],n,distance,scheme,tilt)
        allowed = target_support[row,ids] & (weights>.15)
        visible.append(allowed.reshape(-1,len(full)).any(axis=0))
    initial = np.zeros(len(full),dtype=bool)
    initial[np.ravel_multi_index((original+n//2).T,(n,)*3)] = True
    scope = (np.sum(visible,axis=0) >= len(anchors)-1) | initial
    geometry = full[scope]
    starting = initial[scope]
    home_layers = (geometry[:,1]+n//2)//(n//3)
    home_pixels = pixel_ids(geometry,n)+home_layers*n*n
    prior_aim = prior_ids = None
    if layer_prior:
        probability = np.load(layer_prior).astype(np.float32)
        if probability.shape != (3,n,n):
            raise ValueError("The layer prior must have shape (3, grid, grid)")
        prior_aim = torch.from_numpy(probability.ravel()).to(device)
        prior_ids = torch.from_numpy(home_pixels).to(device,dtype=torch.long)
    snapshots = [course[row][scope] for row in anchors]
    x,z = tilt
    train_lights = [(distance,tilt)]
    if distance:
        train_lights.extend(((distance*.91,tilt),(distance*1.12,tilt)))
        test_lights = [(distance*v,tilt) for v in (.83,1.04,1.24)]
    else:
        train_lights.extend(((0,(x-.9,z+.9)),(0,(x+.9,z-.9))))
        test_lights = [(0,(x+a,z+b)) for a,b in ((1.65,1.65),(-1.65,-1.65),(.4,1.25))]
    per_probe = [[map_points(points,n,value,scheme,direction) for points in snapshots] for value,direction in train_lights]
    reference = per_probe[0]
    aim = torch.from_numpy(targets.reshape(len(targets),-1)).to(device,dtype=torch.float32)
    pairs = np.stack([[pair[0] for pair in view] for view in per_probe])
    portions = np.stack([[pair[1] for pair in view] for view in per_probe])
    ids = torch.from_numpy(pairs).to(device,dtype=torch.long)
    contributions = torch.from_numpy(portions).to(device)
    samples_per_voxel = ids.shape[-1]//len(geometry)
    first,last = [torch.from_numpy(idx).to(device,dtype=torch.long) for idx in neighbors(geometry,n)]
    logits = torch.nn.Parameter(torch.where(torch.from_numpy(starting).to(device),1.3,-6.0))
    adam = torch.optim.Adam([logits],lr=.084)
    baseline = np.stack([metrics(spot(n,p,starting),targets) for p in per_probe])
    trace = []

    def check(current,threshold):
        fits = np.stack([metrics(spot(n,p,current),targets) for p in per_probe])
        score = .55*fits[0].min()+.28*fits[0].mean()+.17*fits[1:].mean()
        return score,current,fits,threshold

    best = check(starting,None)
    for step in range(1,steps+1):
        density = F.softplus(logits)
        holder = torch.zeros((len(per_probe),len(anchors),n*n+1),device=device)
        ray_density = holder.scatter_add_(2,ids,contributions*density.repeat(samples_per_voxel))[:,:,:-1]
        coverage = -torch.expm1(-ray_density)
        scores = (coverage*aim).sum(dim=2)/((coverage*(1-aim)).sum(dim=2)+aim.sum(dim=1))
        smoothness = (logits[first].sigmoid()-logits[last].sigmoid()).abs().mean()
        loss = 1-scores[0].mean()+.53*(1-scores[0].min())+.38*(1-scores[1:].mean())+.17*smoothness
        if prior_ids is not None:
            planar = torch.zeros_like(prior_aim).scatter_add_(0,prior_ids,density)
            reveal = -torch.expm1(-planar)
            mismatch = (reveal-prior_aim).abs()
            loss += prior_weight*((1+prior_aim)*mismatch).mean()
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        if step%70==0 or step==steps:
            learned = logits.detach().cpu().numpy()
            for threshold in (-1.2,-.65,-.2,.3,.8,1.3,1.8,2.3):
                proposal = check(learned>=threshold,threshold)
                if proposal[0]>best[0]:
                    best = proposal
            trace.append(dict(step=step,loss=float(loss.detach()),best=best[2].tolist()))
            print(step,best[2][0].tolist(),flush=True)
    _,selected,after,cutoff = best
    shape = geometry[selected]
    depth,audit = depth_audit(shape,n)
    traveled = poses(shape,n,info["moves"])
    orthographic = np.stack([project(traveled[j],n) for j in anchors])
    perspective = spot(n,reference,selected)
    held_tests = [[map_points(p,n,d,scheme,direction) for p in snapshots] for d,direction in test_lights]
    check_before = [metrics(spot(n,p,starting),targets).tolist() for p in held_tests]
    check_after = [metrics(spot(n,p,selected),targets).tolist() for p in held_tests]
    details = dict(distance=distance,tilt=tilt,ray_mapping=scheme,training_lights=train_lights,
                   layer_prior=layer_prior.name if layer_prior else None,prior_weight=prior_weight,
                   baseline=baseline.tolist(),optimized=after.tolist(),test_lights=test_lights,
                   heldout_before=check_before,heldout_after=check_after,threshold=cutoff,trace=trace)
    info.update(iou=metrics(orthographic,targets).tolist(),depth_states=audit,voxels=len(shape))
    saved = {}
    if distance:
        info.update(point_fit=details,point_iou=after[0].tolist())
        saved.update(point_shadows=perspective,point_control=spot(n,reference,starting))
    else:
        info.update(directional_fit=details,fit_tilt=tilt,directional_iou=after[0].tolist())
        saved.update(directional_shadows=perspective)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=shape,targets=targets,shadows=orthographic,depth_shadows=depth,**saved)
    print(json.dumps({k:v for k,v in details.items() if k!="trace"}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--distance",type=float,default=3.4)
    parser.add_argument("--steps",type=int,default=840)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--rays",choices=("splat","box"),default="splat")
    parser.add_argument("--tilt",type=float,nargs=2,default=(0.,0.))
    parser.add_argument("--layer-prior",type=Path)
    parser.add_argument("--prior-weight",type=float,default=.28)
    args = parser.parse_args()
    if args.device=="cpu":
        torch.set_num_threads(3)
    fit(args.model,args.out,args.distance,args.steps,args.device,args.rays,tuple(args.tilt),
        args.layer_prior,args.prior_weight if args.layer_prior else 0.)
