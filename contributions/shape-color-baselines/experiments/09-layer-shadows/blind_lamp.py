"""Estimate a fixed lamp from three shadow observations and a learned shape prior."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from continuous_currents import cast,evidence,grids,observed_rank,refine,saved_model,verify
from mesh_shadow_benchmark import OPTICS,nominal
from train_currents import SHAPE
from train_layers import iou,sample


def optics(dimensions,choices,surface):
    offsets=dimensions[:,None]*surface
    slopes=torch.tan(torch.deg2rad(choices[:,:2]))*surface.new_tensor([-1.,1.])
    radius=choices[:,2,None]
    zoom=torch.where(radius>0,1/(1+offsets/radius.clamp_min(.1)),1.)
    shifts=2*offsets[:,:,None]*zoom[:,:,None]*slopes[:,None]
    return shifts[:,None],zoom[:,None]


def predict(net,angles,wanted,ratio,candidates,seed):
    band=angles.new_tensor([-1.,0.,1.])
    tilt,scale=optics(ratio,candidates,band)
    projection=grids(angles,SHAPE,tilt,scale)
    clues,_,counts=evidence(wanted,angles,projection,tilt,scale)
    guess=sample(net,clues,counts,seed,22).clone()
    return guess,projection


def select(net,angles,wanted,ratio,choices,seed,batch):
    count=len(wanted)
    condition=angles.device
    columns=len(choices)
    grid=torch.as_tensor(choices,device=condition,dtype=angles.dtype)
    bodies=[]
    scores=[]
    for begin in range(0,count*columns,batch):
        index=torch.arange(begin,min(begin+batch,count*columns),device=condition)
        scene=index//columns
        candidate=index%columns
        data=wanted[scene]
        guess,project=predict(net,angles[scene],data,ratio[scene],grid[candidate],seed+begin)
        bodies.append(guess.cpu())
        scores.append(observed_rank(guess,project,data).cpu())
    ranked=torch.cat(scores).reshape(count,columns).argsort(dim=1,descending=True)[:,:4]
    forms=torch.cat(bodies).reshape(count,columns,3,*SHAPE)
    outcome=[]
    fields=[]
    for offset in range(0,count,8):
        number=min(8,count-offset)
        batch_id=torch.arange(number)
        order=ranked[offset:offset+number]
        known=wanted[offset:offset+number]
        fixed=angles[offset:offset+number]
        mass=(forms[offset+batch_id,order[:,0]]>=.5).float().mean((1,2,3)).to(condition)
        guesses=forms[offset+batch_id[:,None],order].reshape(-1,3,*SHAPE).to(condition)
        options=grid[order.to(condition)].reshape(-1,3)
        tilt,zoom=optics(ratio[offset:offset+number].repeat_interleave(4),options,angles.new_tensor([-1,0,1]))
        projection=grids(fixed.repeat_interleave(4,dim=0),SHAPE,tilt,zoom)
        repeated=known.repeat_interleave(4,dim=0)
        objects=refine(guesses,projection,repeated,mass.repeat_interleave(4),64,.15)
        ranking=observed_rank(objects,projection,repeated).reshape(number,4)
        slot=ranking.argmax(1)+4*torch.arange(number,device=condition)
        outcome.append(objects[slot])
        fields.append(options[slot])
    return torch.cat(outcome),torch.cat(fields)


def run(source,model,out,seed):
    device=torch.device('cuda')
    verify(device)
    net,_=saved_model(model,device)
    net.eval()
    report={}
    with np.load(source) as input:
        sizes=input['sizes']
        names=input['names']
        states=torch.as_tensor(input['angles'],device=device)
        known,hold=states[:,:3],states[:,3:]
        depth=torch.as_tensor(sizes//3/sizes,dtype=states.dtype,device=device)
        for setup in ('angled','led'):
            if setup not in input:
                continue
            tx,tz=(-12.,-6.,0.,6.,12.),(-8.,-4.,0.,4.,8.)
            ds=(0.,) if setup=='angled' else (2.65,3.4,4.7,6.5)
            choices=list(product(tx,tz,ds))
            observed=torch.as_tensor(input[setup][:,:3],dtype=torch.float32,device=device)
            unseen=torch.as_tensor(input[setup][:,3:],dtype=torch.float32,device=device)
            geometry,estimate=select(net,known,observed,depth,choices,seed,42)
            true_tilt,true_distance,_=OPTICS[setup]
            true_offsets,scale=nominal(sizes,true_tilt,true_distance,device)
            hidden=grids(hold,SHAPE,true_offsets,scale)
            good=grids(known,SHAPE,true_offsets,scale)
            center,_,extras=evidence(observed,known,good,true_offsets,scale)
            approximate=sample(net,center,extras,seed,28).clone()
            same_mass=geometry.mean((1,2,3))
            calibrated=refine(approximate,good,observed,same_mass,64,.15)
            result=np.stack([iou(cast(form,hidden,hold.shape[1])>=.5,unseen>=.5).mean(1).cpu().numpy()
                              for form in (calibrated,geometry)],axis=1)
            actual=estimate.cpu().numpy()
            measure=dict(calibrated_mean=float(result[:,0].mean()),blind_mean=float(result[:,1].mean()),
                         mean_angle_error_degrees=float(np.linalg.norm(actual[:,:2]-true_tilt,axis=1).mean()),
                         mean_absolute_distance_error_widths=float(abs(actual[:,2]-true_distance).mean()))
            report[setup]=dict(truth=[*true_tilt,true_distance],candidates=len(choices),
                               source_cases=names.tolist(),selection=actual.tolist(),heldout_ious=result.tolist(),**measure)
            print(setup,measure,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'blind-calibration.json').write_text(json.dumps(dict(seed=seed,light_type_given=True,
           lamp_true_value_shared_but_estimated_per_sculpture=True,results=report),indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('weights',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=152151)
    a=p.parse_args()
    run(a.data,a.weights,a.out,a.seed)
