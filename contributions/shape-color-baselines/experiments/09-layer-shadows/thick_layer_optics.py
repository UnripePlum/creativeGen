"""Evaluate a thickness-aware shadow model against a single projection plane."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from continuous_currents import cast,evidence,grids,orientations,refine,saved_model,verify
from mesh_shadow_benchmark import OPTICS,nominal
from train_currents import SHAPE
from train_layers import iou,sample


def slabs(angles,sizes,tilt,distance,thickness,device):
    depth=(np.asarray(sizes)//3/np.asarray(sizes))[:,None]*np.array([-1.,0.,1.])
    slopes=np.tan(np.deg2rad(tilt))*np.array([-1.,1.])
    coordinates=[]
    offsets=(-thickness,0.,thickness) if thickness else (0.,)
    for shift in offsets:
        section=depth+shift
        scale=1/(1+section/distance) if distance else np.ones_like(section)
        offset=2*section[:,:,None]*scale[:,:,None]*slopes
        coordinates.append(grids(angles,SHAPE,
            torch.as_tensor(offset,dtype=torch.float32,device=device)[:,None],
            torch.as_tensor(scale,dtype=torch.float32,device=device)[:,None]))
    return tuple(coordinates)


def volume_cast(layers,maps,views):
    if len(maps)==1:
        return cast(layers,maps[0],views)
    parts=torch.stack([orientations(layers,coordinates,views) for coordinates in maps]).amax(0)
    return 1-(1-parts).prod(2)


def measured(masks,target):
    return iou(masks>=.5,target>=.5).mean(1).cpu().numpy()


def intervals(deltas,rng):
    draws=rng.choice(deltas,(16000,len(deltas)),replace=True).mean(1)
    return np.quantile(draws,[.025,.975]).tolist()


def evaluate(record,model,out,seed):
    device=torch.device('cuda')
    verify(device)
    rng=np.random.default_rng(seed+912)
    network,_=saved_model(model,device)
    network.eval()
    result={}
    with np.load(record) as source:
        sizes=source['sizes']
        titles=source['names']
        path=torch.as_tensor(source['angles'],device=device)
        incoming,held=path[:,:3],path[:,3:]
        standalone=np.asarray([name.startswith('independent-') for name in titles])
        calibration=standalone&(np.arange(len(titles))<8)
        unseen=standalone&~calibration
        for name in ('angled','led'):
            if name not in source:
                continue
            tilt,distance,_=OPTICS[name]
            body=torch.as_tensor(source[name],device=device,dtype=torch.float32)
            known,test=body[:,:3],body[:,3:]
            shifted,zoom=nominal(sizes,tilt,distance,device)
            spotlight=grids(incoming,SHAPE,shifted,zoom)
            cond,_,numbers=evidence(known,incoming,spotlight,shifted,zoom)
            guess=sample(network,cond,numbers,seed,28).clone()
            mass=(guess>=.5).float().mean((1,2,3))
            candidates={}
            for depth in (0.,.018,.036,.054,.075,.095):
                beam=slabs(incoming,sizes,tilt,distance,depth,device)
                missing=slabs(held,sizes,tilt,distance,depth,device)
                result_shape=refine(guess,beam,known,mass,88,.12,forward=volume_cast)
                known_mask=volume_cast(result_shape,beam,3)
                hidden_mask=volume_cast(result_shape,missing,held.shape[1])
                visible_error=(known_mask-known).abs().mean((1,2,3)).cpu().numpy()
                visible_iou=measured(known_mask,known)
                hidden_iou=measured(hidden_mask,test)
                candidates[depth]=dict(observed_errors=visible_error.tolist(),observed_ious=visible_iou.tolist(),
                                       hidden_ious=hidden_iou.tolist())
            chosen=min(candidates,key=lambda d:np.mean(np.asarray(candidates[d]['observed_errors'])[calibration]))
            selected=np.asarray(candidates[chosen]['hidden_ious'])
            thin=np.asarray(candidates[0.]['hidden_ious'])
            difference=selected[unseen]-thin[unseen]
            result[name]=dict(chosen_half_thickness_widths=chosen,
                              heldout_geometry_count=int(unseen.sum()),heldout_mean_thin=float(thin[unseen].mean()),
                              heldout_mean_thick=float(selected[unseen].mean()),heldout_difference=float(difference.mean()),
                              heldout_paired_interval=intervals(difference,rng),
                              art_thin=thin[~standalone].tolist(),art_thick=selected[~standalone].tolist(),
                              candidates=candidates)
            print(name, {key:value for key,value in result[name].items() if key!='candidates'},flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'thickness-test.json').write_text(json.dumps(dict(seed=seed,calibration_uses_known_only=True,
                calibrated_scene_names=titles[calibration].tolist(),evaluation_names=titles[unseen].tolist(),
                art_names=titles[~standalone].tolist(),results=result),indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('record',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=108672)
    a=p.parse_args()
    evaluate(a.record,a.model,a.out,a.seed)
