"""Test whether the learned ambiguity helps choose the next physical quarter turn."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
import torch

from currents_inference import OBSERVED
from train_currents import (STATES,evidence,geometry_control,independent_forms,mask_iou,
                            numpy_cast,projected)
from train_layers import LayerDiffusion,sample


def neighbors(state):
    return np.stack([(state+sign*offset)%4 for offset in np.eye(3,dtype=int) for sign in (-1,1)])


def model_inputs(wall,poses,device):
    seen=torch.from_numpy(wall.astype(np.float32))[None].to(device)
    poses=torch.from_numpy(np.array(poses))[None].to(device)
    cond,allow=evidence(seen,poses)
    measure=torch.tensor([len(wall)/8,float(4*cond.mean())],device=device)[None]
    return cond,allow,measure


def entropy(probability):
    mid=probability.clip(1e-7,1-1e-7)
    return (-mid*np.log2(mid)-(1-mid)*np.log2(1-mid)).sum(axis=(-2,-1))


def predict(model,cond,measure,seed,count):
    return sample(model,cond.repeat(count,1,1,1),measure.repeat(count,1),seed,30)


def choice(name,moves,obs,known,model,seed,draws,random,device):
    if name=='random':
        return int(random.integers(len(moves)))
    cond,allow,measure=model_inputs(known,obs,device)
    requested=torch.from_numpy(moves)[None].to(device)
    if name=='learned':
        predictions=predict(model,cond,measure,seed,draws)
        # Use the spread among shape draws at each reachable pose.
        views=projected((predictions>.5).float(),requested.expand(draws,-1,-1))
        probabilities=views.mean(0).cpu().numpy()
    else:
        # The ray-based control uses the exact set of feasible cells and uniquely forced cells.
        prior=.43*allow+.57*(cond>.95)
        probabilities=projected(prior,requested)[0].cpu().numpy()
    return int(np.argmax(entropy(probabilities)))


def one_path(name,model,truth,seed,extra,draws,device):
    sequence=list(OBSERVED.copy())
    random=np.random.default_rng(seed+7)
    wall=numpy_cast(truth,OBSERVED)
    versions={3:wall}
    for i in range(extra):
        candidates=np.asarray([option for option in neighbors(sequence[-1]) if not np.any(np.all(option==sequence,axis=1))])
        if not len(candidates):
            raise ValueError('This short optical route has no unvisited adjacent state.')
        selected=choice(name,candidates,sequence,wall,model,seed+101*i,draws,random,device)
        sequence.append(candidates[selected])
        wall=numpy_cast(truth,np.array(sequence))
        versions[len(sequence)]=wall
    return np.array(sequence),versions


def shape_at(model,wall,poses,seed,draws,device):
    cond,allow,count=model_inputs(wall,poses,device)
    proposals=(predict(model,cond,count,seed,draws)>.5).cpu().numpy()
    accuracy=[mask_iou(numpy_cast(proposal,poses),wall).mean() for proposal in proposals]
    raw=proposals[int(np.argmax(accuracy))]
    return geometry_control(allow[0].cpu().numpy()>.5,wall,poses,raw)


def plot_example(truth,stems,out):
    n=3+max(len(path)-3 for path in stems.values())
    canvas=Image.new('RGB',(n*120+180,3*138+35),'#152029')
    labels=ImageDraw.Draw(canvas)
    labels.text((15,10),'Three initial views, then one legal 90° turn per new observation',fill='#f1e2c4')
    for i,(name,turns) in enumerate(stems.items()):
        y=35+i*138
        labels.text((16,y+48),name,fill='#f1e2c4')
        for j,(angles,mask) in enumerate(zip(turns,numpy_cast(truth,turns))):
            view=Image.fromarray(np.where(mask[...,None],np.array([34,42,49]),np.array([233,223,188])).astype(np.uint8))
            canvas.paste(view.resize((110,105),Image.Resampling.LANCZOS),(169+120*j,y))
            caption=' / '.join(str(int(value*90)) for value in angles)
            labels.text((171+120*j,y+109),caption,fill='#f1e2c4')
    canvas.save(out/'query-example.jpg',quality=92)


def run(checkpoint,raw,out,seed,cases,draws):
    device=torch.device('cuda')
    loaded=torch.load(checkpoint,map_location=device,weights_only=True)
    m=LayerDiffusion(loaded['width']).to(device)
    m.load_state_dict(loaded['model'])
    m.eval()
    out.mkdir(parents=True,exist_ok=True)
    phases=(3,4,5,6,8)
    methods=('learned','geometry','random')
    report={}
    for family,newstyle in (('same-form',False),('wider-curves',True)):
        lines=[]
        truth=independent_forms(raw,cases,seed+2000*int(newstyle),newstyle)
        for case,form in enumerate(truth):
            key=seed+case*1231
            paths={method:one_path(method,m,form,key,5,draws,device) for method in methods}
            requested=np.concatenate([pair[0] for pair in paths.values()])
            blind=np.asarray([state for state in STATES if not np.any(np.all(state==requested,axis=1))])
            real=numpy_cast(form,blind)
            piece={}
            for method,(seq,views) in paths.items():
                measured={}
                for count in phases:
                    estimate=shape_at(m,views[count],seq[:count],key+count*7,draws,device)
                    measured[count]=dict(blind_iou=float(mask_iou(numpy_cast(estimate,blind),real).mean()),
                                         layer_iou=float(mask_iou(estimate,form).mean()))
                piece[method]=dict(angles=(seq*90).tolist(),measurements=measured)
            lines.append(dict(case=case,common_blind_poses=len(blind),methods=piece))
            if case==0 and not newstyle:
                plot_example(form,{name:value[0] for name,value in paths.items()},out)
            if (case+1)%12==0:
                print(family,case+1,'cases',flush=True)
        averages={method:{count:{field:float(np.mean([entry['methods'][method]['measurements'][count][field] for entry in lines]))
                                  for field in ('blind_iou','layer_iou')} for count in phases} for method in methods}
        paired={}
        for label in ('geometry','random'):
            samples=np.asarray([[row['methods']['learned']['measurements'][p]['blind_iou']-
                                 row['methods'][label]['measurements'][p]['blind_iou'] for p in phases] for row in lines])
            rng=np.random.default_rng(seed+55)
            retries=samples[rng.integers(len(samples),size=(4000,len(samples)))].mean(axis=1)
            paired[label]=dict(delta=samples.mean(0).tolist(),bootstrap_ci=np.quantile(retries,[.025,.975],axis=0).T.tolist())
        report[family]=dict(averages=averages,paired=paired,cases=lines)
        (out/'view-selection.json').write_text(json.dumps(dict(test_seed=seed,traces_per_family=cases,phases=phases,
                                                               proposals_per_query=draws,data=report),indent=2),encoding='utf-8')
        print(family,json.dumps(averages),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=1594551)
    p.add_argument('--cases',type=int,default=48)
    p.add_argument('--draws',type=int,default=12)
    a=p.parse_args()
    run(a.checkpoint,a.raw,a.out,a.seed,a.cases,a.draws)
