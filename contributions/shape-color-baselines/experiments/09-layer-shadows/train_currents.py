"""Infer three rotating layers from a handful of their combined shadows."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from current_study import STATES, axial_profile, portrait, recipe
from train_layers import LayerDiffusion, iou, sample, signal


SHAPE=(49,49)


def mask_bank(raw,out,items,seed):
    random=np.random.default_rng(seed)
    libraries=[]
    for layer,subject in enumerate(('coral','frond','feather')):
        files=sorted(raw.glob(f'{subject}-*.png'))
        sources=files[:-10] if subject=='feather' else files
        textures=[profile for name in sources
                  for profile in (axial_profile(name),) if profile is not None]
        texture=np.stack(textures or [np.ones(28)])
        choice=random.integers(len(texture),size=items)
        masks=[]
        for index in choice:
            design=recipe(random,layer)
            density=texture[int(index)]
            if random.uniform()<.22:
                density=np.ones_like(density)
            masks.append(portrait(SHAPE[0],design,density,layer))
        libraries.append(np.stack(masks))
        print('Layer',layer+1,'bank',len(masks),'textures',len(textures),flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,bank=np.stack(libraries))


def oriented(volumes, states):
    batch, layers = volumes.shape[:2]
    staged = torch.stack([volumes.rot90(-turn,(-2,-1)) for turn in range(4)],dim=2)
    return staged[torch.arange(batch,device=volumes.device)[:,None,None],
                  torch.arange(layers,device=volumes.device)[None,None],states]


def projected(volumes,states):
    return 1-(1-oriented(volumes,states)).prod(dim=2)


def evidence(wall,states):
    reversed_=torch.stack([wall.rot90(turn,(-2,-1)) for turn in range(4)],dim=2)
    b=torch.arange(len(wall),device=wall.device)[:,None,None]
    k=torch.arange(wall.shape[1],device=wall.device)[None,:,None]
    visual=reversed_[b,k,states].amin(dim=1)
    candidates=oriented(visual,states)
    exclusive=candidates*(candidates.sum(dim=2,keepdim=True)==1)
    votes=torch.stack([exclusive.rot90(turn,(-2,-1)) for turn in range(4)],dim=3)
    layers=torch.arange(3,device=wall.device)[None,None,:]
    unique=votes[b,k,layers,states].amax(dim=1)
    return visual*.52+unique*.48,visual


def cases(bank,count,frames,random):
    order=torch.rand((count,64),device=bank.device,generator=random).argsort(dim=1)
    all_states=torch.as_tensor(STATES,device=bank.device)
    scenes=all_states[order[:,:frames]]
    draw=torch.randint(bank.shape[1],(count,3),device=bank.device,generator=random)
    geometry=bank[torch.arange(3,device=bank.device)[None],draw].float()
    wall=projected(geometry,scenes)
    condition,allow=evidence(wall,scenes)
    numbers=torch.stack((torch.full_like(draw[:,0],frames)/8,condition.mean(dim=(1,2,3))*4),dim=1)
    return geometry,wall,scenes,condition,numbers,allow,order


def train(bankfile,out,steps,batch,width,seed,physics):
    target=torch.device('cuda')
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    bank=torch.from_numpy(np.load(bankfile)['bank']).to(target)
    held=bank[:,:128].clone()
    training=bank[:,128:]
    random=torch.Generator(device=target).manual_seed(seed+72)
    valid=torch.Generator(device=target).manual_seed(seed+1103)
    known={count:cases(held,32,count,valid) for count in (3,5,8)}
    model=LayerDiffusion(width).to(target)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00029,weight_decay=4e-4)
    out.mkdir(parents=True,exist_ok=True)
    log=[]
    begin=time.perf_counter()
    best=-1.
    for tick in range(1,steps+1):
        count=(3,5,8)[(tick-1)%3]
        clean,wall,path,cond,nums,_,_=cases(training,batch,count,random)
        t=torch.rand(batch,device=target,generator=random)*.994+.003
        amount=signal(t)[:,None,None,None]
        noisy=amount.sqrt()*(2*clean-1)+(1-amount).sqrt()*torch.randn(clean.shape,device=target,generator=random)
        logits=model(noisy,cond,nums,t)
        decoded=logits.sigmoid()
        pixel=F.binary_cross_entropy_with_logits(logits,clean,pos_weight=torch.tensor(2.,device=target))
        overlap=1-(2*(decoded*clean).sum((2,3))+1)/(decoded.sum((2,3))+clean.sum((2,3))+1)
        actual=projected(decoded,path)
        source=F.binary_cross_entropy(actual.clamp(1e-6,1-1e-6),wall)
        loss=pixel+.22*overlap.mean()+physics*source
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        optimizer.step()
        if tick%600==0 or tick in (1,steps):
            metrics={}
            for views,(geom,seen,state,condition,record,_,order) in known.items():
                with torch.no_grad():
                    result=(sample(model,condition,record,seed+13,26)>=.5).float()
                    undisclosed=torch.as_tensor(STATES,device=target)[order[:,views:]]
                    estimated=projected(result,undisclosed)>.5
                    truth=projected(geom,undisclosed)>.5
                    metrics[views]=dict(layers=float(iou(result.bool(),geom.bool()).mean()),
                                        seen=float(iou(projected(result,state)>.5,seen.bool()).mean()),
                                        held=float(iou(estimated,truth).mean()))
            report=dict(step=tick,loss=float(loss.detach()),metrics=metrics,elapsed=time.perf_counter()-begin)
            print(json.dumps(report),flush=True)
            log.append(report)
            merit=np.mean([result['held'] for result in metrics.values()])
            if merit>best:
                best=merit
                torch.save(dict(model=model.state_dict(),width=width,physics=physics),out/'best.pt')
    torch.save(dict(model=model.state_dict(),width=width,physics=physics),out/'last.pt')
    (out/'training.json').write_text(json.dumps(dict(seed=seed,steps=steps,batch=batch,width=width,physics=physics,
                                                    bank=str(bankfile),bank_items=training.shape[1],trace=log),indent=2))


def numpy_cast(forms,states):
    staged=np.stack([np.rot90(forms,-turn,axes=(1,2)) for turn in range(4)])
    return staged[states,np.arange(3)[None]].any(axis=1)


def geometry_control(allowed,wall,states,proposal):
    dims=allowed.shape
    plane=dims[1]*dims[2]
    identity=np.arange(3*plane).reshape(dims)
    index=np.stack([np.rot90(identity,-turn,axes=(1,2)) for turn in range(4)])
    observed=index[states,np.arange(3)[None]].transpose(0,2,3,1).reshape(-1,3)
    evidence=observed[wall.ravel()]
    permissible=allowed.ravel()
    allowed_rays=permissible[evidence]
    if not allowed_rays.any(axis=1).all():
        raise ValueError('Observed masks contain contradictory rays.')
    chosen=(allowed&proposal).ravel()
    marked=np.any(chosen[evidence],axis=1)
    center=np.stack([ndimage.distance_transform_edt(mask) for mask in allowed]).ravel()
    center/=max(1.,center.max())
    while not marked.all():
        pending=evidence[~marked][allowed_rays[~marked]]
        cover=np.bincount(pending,minlength=chosen.size)
        guess=int(np.argmax(cover+.28*center))
        chosen[guess]=True
        marked|=(evidence==guess).any(axis=1)
    assert np.array_equal(numpy_cast(chosen.reshape(dims),states),wall)
    return chosen.reshape(dims)


def independent_forms(raw,count,seed,broader):
    random=np.random.default_rng(seed)
    prepared=np.stack([profile for f in sorted(raw.glob('feather-*.png'))[-10:]
                       for profile in (axial_profile(f),) if profile is not None])
    shapes=[]
    for _ in range(count):
        batch=[]
        for layer in range(3):
            parameters=recipe(random,layer)
            if broader:
                for arm in parameters['arms']:
                    arm[2]*=random.uniform(.50,1.60)
                    arm[4]*=random.uniform(.72,1.32)
                if random.uniform()<.50:
                    parameters['arms'][0][3]*=.78
            p=prepared[int(random.integers(len(prepared)))]
            batch.append(portrait(SHAPE[0],parameters,p,layer))
        shapes.append(batch)
    return np.asarray(shapes)


def mask_iou(one,two):
    return (one&two).sum(axis=(-2,-1))/(one|two).sum(axis=(-2,-1)).clip(1)


def evaluate(models,raw,out,seed,count,draws):
    device=torch.device('cuda')
    controls={}
    for path in models:
        checkpoint=torch.load(path,map_location=device,weights_only=True)
        network=LayerDiffusion(checkpoint['width']).to(device)
        network.load_state_dict(checkpoint['model'])
        network.eval()
        controls[path.parent.name]=network
    out.mkdir(parents=True,exist_ok=True)
    report={}
    random=np.random.default_rng(seed+97)
    for label,varied in (('same-form',False),('wider-curves',True)):
        bodies=independent_forms(raw,count,seed+int(varied)*107,varied)
        for known in (3,5,8):
            records=[]
            for case,truth in enumerate(bodies):
                order=random.permutation(64)
                observed,hidden=STATES[order[:known]],STATES[order[known:]]
                wall=numpy_cast(truth,observed)
                follow=numpy_cast(truth,hidden)
                viewed=torch.from_numpy(wall.astype(np.float32))[None].to(device)
                poses=torch.from_numpy(observed)[None].to(device)
                cond,allow=evidence(viewed,poses)
                view=torch.tensor([known/8,float(cond.mean()*4)],device=device)[None].repeat(draws,1)
                allowed=allow[0].cpu().numpy()>.5
                details={}
                representative={}
                for method,model in controls.items():
                    pools=sample(model,cond.repeat(draws,1,1,1),view,seed+81*case,28).cpu().numpy()
                    scores=[mask_iou(numpy_cast(p>=.5,observed),wall).mean() for p in pools]
                    proposed=pools[int(np.argmax(scores))]>=.5
                    exact=geometry_control(allowed,wall,observed,proposed)
                    mass=int(exact.sum())
                    detail=np.stack([ndimage.distance_transform_edt(part) for part in allowed])
                    guess=np.zeros(allowed.size,dtype=bool)
                    candidates=np.flatnonzero(allowed.ravel())
                    preference=candidates[np.argsort(detail.ravel()[candidates],kind='stable')]
                    guess[preference[-max(1,round(.52*mass)):]]=True
                    baseline=geometry_control(allowed,wall,observed,guess.reshape(allowed.shape))
                    remaining=mass-int(baseline.sum())
                    if remaining>0:
                        candidates=preference[~baseline.ravel()[preference]]
                        baseline.ravel()[candidates[-remaining:]]=True
                    for name,form in (('raw',proposed),('repaired',exact),('geometric',baseline),('hull',allowed)):
                        update=dict(layers=float(mask_iou(form,truth).mean()),
                                    seen=float(mask_iou(numpy_cast(form,observed),wall).mean()),
                                    unseen=float(mask_iou(numpy_cast(form,hidden),follow).mean()),pixels=int(form.sum()))
                        details[f'{method} {name}']=update
                    representative.update({f'{method}_raw':proposed,f'{method}_repaired':exact,f'{method}_geometry':baseline})
                records.append(details)
                if case==0:
                    np.savez_compressed(out/f'{label}-{known}.npz',truth=truth,seen=wall,observed=observed,**representative)
            averages={name:{score:float(np.mean([row[name][score] for row in records])) for score in records[0][name]}
                      for name in records[0]}
            report[f'{label}-{known}']=dict(means=averages,per_case=records,withheld=64-known)
            payload=dict(seed=seed,cases_per_series=count,samples_per_model=draws,arms=[str(p) for p in models],results=report)
            (out/'partial-observations.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
            print(label,known,json.dumps(averages),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    make=sub.add_parser('bank')
    make.add_argument('raw',type=Path)
    make.add_argument('out',type=Path)
    make.add_argument('--items',type=int,default=2450)
    make.add_argument('--seed',type=int,default=199491)
    fit=sub.add_parser('train')
    fit.add_argument('bank',type=Path)
    fit.add_argument('out',type=Path)
    fit.add_argument('--steps',type=int,default=9000)
    fit.add_argument('--batch',type=int,default=38)
    fit.add_argument('--width',type=int,default=24)
    fit.add_argument('--seed',type=int,default=299531)
    fit.add_argument('--physics',type=float,default=.56)
    check=sub.add_parser('test')
    check.add_argument('raw',type=Path)
    check.add_argument('out',type=Path)
    check.add_argument('models',nargs='+',type=Path)
    check.add_argument('--seed',type=int,default=848272)
    check.add_argument('--cases',type=int,default=48)
    check.add_argument('--draws',type=int,default=6)
    a=p.parse_args()
    if a.operation=='bank':
        mask_bank(a.raw,a.out,a.items,a.seed)
    elif a.operation=='train':
        train(a.bank,a.out,a.steps,a.batch,a.width,a.seed,a.physics)
    else:
        evaluate(a.models,a.raw,a.out,a.seed,a.cases,a.draws)
