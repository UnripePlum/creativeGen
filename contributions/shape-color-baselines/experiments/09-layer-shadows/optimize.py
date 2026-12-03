"""Fit opaque layer geometry with differentiable wall coverage and rigid poses."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from search import depth_audit, lattice, metrics, pixel_ids, poses, project


def hard_shadows(points,n,route,checkpoints):
    course=poses(points,n,route)
    return np.stack([project(course[i],n) for i in checkpoints])


def neighbors(coords,n):
    decoded=np.ravel_multi_index((coords+n//2).T,(n,)*3)
    lookup=np.full(n**3,-1,dtype=np.int32)
    lookup[decoded]=np.arange(len(decoded))
    center=coords+n//2
    left,right=[],[]
    for axis in range(3):
        along=center[:,axis]
        allowed=along%(n//3)!=n//3-1
        starts=np.flatnonzero(allowed)
        next_ids=lookup[decoded[starts]+n**(2-axis)]
        found=next_ids>=0
        left.extend(starts[found])
        right.extend(next_ids[found])
    return np.array(left),np.array(right)


def optimize(path,output,steps,smooth,lrate,relief,thin,contour,local_radius=0.,shape_prior=0.):
    start=time.perf_counter()
    info=json.loads(path.with_suffix(".json").read_bytes())
    n=info["n"]
    route=info["moves"]
    checkpoints=info["checkpoints"]
    with np.load(path) as data:
        targets=data["targets"].copy()
        initial=data["points"].copy()
    full=lattice(n)
    placed=poses(full,n,route)
    indices=np.stack([pixel_ids(placed[i],n) for i in checkpoints])
    pixels=targets.reshape(len(checkpoints),-1)
    allowed=np.take_along_axis(pixels,indices,axis=1)
    in_group=allowed.sum(axis=0)>=len(checkpoints)-1
    inside=np.zeros(n**3,dtype=bool)
    inside[np.ravel_multi_index((initial+n//2).T,(n,)*3)]=True
    if local_radius:
        neighborhood=ndimage.distance_transform_edt(~inside.reshape((n,)*3)).ravel()<=local_radius
        in_group &= neighborhood
    in_group |= inside
    sample=full[in_group]
    selected=inside[in_group]
    ids=torch.from_numpy(indices[:,in_group]).to("cuda",dtype=torch.long)
    target=torch.from_numpy(pixels).to("cuda",dtype=torch.float32)
    first,last=[torch.from_numpy(x).to("cuda",dtype=torch.long) for x in neighbors(sample,n)]
    foreground=target.sum(dim=1)
    background=n*n-foreground
    thickness=np.stack([ndimage.distance_transform_edt(mask) for mask in targets])
    oversea=np.stack([ndimage.distance_transform_edt(~mask) for mask in targets])
    weight=((1+thin/np.maximum(1,thickness))*(1+thin*(targets.sum(axis=0,keepdims=True)==1)*.35))
    weight=(weight*targets).reshape(len(checkpoints),-1)
    positive_weight=torch.from_numpy(weight.astype(np.float32)).to("cuda")
    negative_weight=torch.from_numpy((1+np.minimum(6,oversea)/6*contour).reshape(len(checkpoints),-1)
                                     .astype(np.float32)).to("cuda")
    image_gt=target.reshape(-1,n,n)
    edge_x=image_gt.diff(dim=2)
    edge_z=image_gt.diff(dim=1)
    logits=torch.nn.Parameter(torch.where(torch.from_numpy(selected).to("cuda"),.9,-7.0))
    stability=torch.from_numpy(selected.astype(np.float32)).to('cuda')
    adam=torch.optim.Adam([logits],lr=lrate)

    def binary_evals():
        with torch.no_grad():
            scores=logits.detach().cpu().numpy()
            best=None
            for threshold in (-1.25,-.7,-.2,.2,.65,1,1.5,2.1):
                geometry=sample[scores>=threshold]
                if not len(geometry):
                    continue
                result=hard_shadows(geometry,n,route,checkpoints)
                iou=metrics(result,targets)
                key=(float(iou.min()),float(iou.mean()),-len(geometry))
                if best is None or key>best[0]:
                    best=(key,geometry,result,iou.tolist(),threshold)
            return best

    initial_shadows=hard_shadows(initial,n,route,checkpoints)
    baseline=metrics(initial_shadows,targets)
    best=((float(baseline.min()),float(baseline.mean()),-len(initial)),
          initial,initial_shadows,baseline.tolist(),None)
    traces=[]
    for step in range(1,steps+1):
        opacity=torch.sigmoid(logits)
        density=F.softplus(logits)
        depth=torch.zeros_like(target).scatter_add_(1,ids,density.expand(len(checkpoints),-1))
        shadow=-torch.expm1(-depth)
        hit=(shadow*target).sum(dim=1)
        leak=(shadow*(1-target)).sum(dim=1)
        iou=hit/(foreground+leak)
        missed=((1-shadow)*positive_weight).sum(dim=1)/positive_weight.sum(dim=1)
        spill=(shadow*(1-target)*negative_weight).sum(dim=1)/background
        smoothness=(opacity[first]-opacity[last]).abs().mean()
        image=shadow.reshape(-1,n,n)
        boundary=((image.diff(dim=2)-edge_x).abs().mean()+(image.diff(dim=1)-edge_z).abs().mean())
        loss=(1-iou).mean()+.38*missed.max()+.28*spill.mean()+smooth*smoothness+.009*opacity.mean()+contour*boundary
        if shape_prior:
            deviation=(opacity-stability).abs().sum()/stability.sum().clamp_min(1)
            loss+=shape_prior*deviation
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        if step%60==0 or step==steps:
            candidate=binary_evals()
            traces.append(dict(step=step,loss=float(loss.detach()),binary_iou=candidate[3]))
            if candidate[0]>best[0]:
                best=candidate
            print(step,round(float(loss.detach()),4),candidate[3],"voxels",len(candidate[1]),flush=True)

    _,points,shadows,iou,threshold=best
    if relief:
        if any(turn[0]!=1 for turn in route):
            raise ValueError("Depth relief preserves these projections only for turns about the light axis")
        from depth_search import relief_geometry
        components = [(points[:,1]+n//2)//(n//3)==i for i in range(3)]
        points = relief_geometry([project(points[component],n) for component in components],n)
        np.testing.assert_array_equal(hard_shadows(points,n,route,checkpoints),shadows)
    stack,audit=depth_audit(points,n)
    info.update(iou=iou, baseline_iou=baseline.tolist(), steps=steps, smoothness=smooth,
                lr=lrate, threshold=threshold, time_seconds=round(time.perf_counter()-start,3),
                depth_states=audit, traces=traces,voxels=len(points), embossed_relief=relief,
                thin_weight=thin,contour_weight=contour,local_radius=local_radius,shape_prior=shape_prior)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    np.savez_compressed(output,points=points,targets=targets,shadows=shadows,depth_shadows=stack)
    print("accepted",iou,threshold,len(points),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--steps",type=int,default=660)
    parser.add_argument("--smooth",type=float,default=.115)
    parser.add_argument("--lr",type=float,default=.09)
    parser.add_argument("--relief",action="store_true")
    parser.add_argument("--thin",type=float,default=0)
    parser.add_argument("--contour",type=float,default=0)
    parser.add_argument("--local-radius",type=float,default=0.)
    parser.add_argument("--shape-prior",type=float,default=0.)
    args=parser.parse_args()
    optimize(args.model,args.output,args.steps,args.smooth,args.lr,args.relief,args.thin,args.contour,args.local_radius,
             args.shape_prior)
