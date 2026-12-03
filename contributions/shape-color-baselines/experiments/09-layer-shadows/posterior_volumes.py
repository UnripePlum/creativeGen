"""Guide the reverse diffusion of a 3D sculpture with gradients from its own shadows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from check_volumes import compatible, diagnostics, from_grid, light_rays, load, record_file, repair
from train_volumes import all_views, backprojection, lighting_grid, signal


def objective(logits,wall,turns,light,anchor):
    opaque = logits.sigmoid()
    exposed = all_views(opaque,turns,light)
    inside = (exposed*wall).sum((-1,-2))
    outside = (exposed*(1-wall)).sum((-1,-2))
    lost = ((1-exposed)*wall).sum((-1,-2))
    coverage = (inside+.1)/(inside+outside+.92*lost+.1)
    smoothness = 0.
    for dim in (-1,-2,-3):
        smoothness += opaque.diff(dim=dim).square().flatten(1).mean(1)
    drift = (opaque-anchor).square().flatten(1).mean(1)
    return 1-coverage.mean(1)+.24*(1-coverage.min(1).values)+.105*smoothness+.09*drift


@torch.no_grad()
def diffuse(net,walls,signs,slopes,seed,weight,rounds):
    dev = walls.device
    generator = torch.Generator(device=dev).manual_seed(seed)
    n = walls.shape[-1]
    lit = lighting_grid(n,slopes)
    conditioning = backprojection(walls,signs,lighting_grid(n,slopes,inverse=True))
    volume = torch.randn(conditioning[:,0].shape,device=dev,generator=generator)
    times = torch.linspace(.991,.009,rounds,device=dev)
    for step,t in enumerate(times):
        with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=walls.is_cuda):
            logits = net(volume,conditioning,slopes,t.expand(len(volume))).float()
        clean = logits.sigmoid()
        if weight and step>2:
            logits = logits.clamp(-9,9).detach()
            adjust = weight * (.28+.72*(1-float(t)))
            for _ in range(2):
                with torch.enable_grad():
                    observed = logits.detach().requires_grad_(True)
                    loss = objective(observed,walls,signs,lit,clean)
                    gradient, = torch.autograd.grad(loss.sum(),observed)
                magnitude = gradient.square().flatten(1).mean(1).sqrt().clamp_min(1e-6)
                step_gradient = (gradient/magnitude[:,None,None,None]).clamp(-3,3)
                logits = logits - adjust*step_gradient
            probability = logits.sigmoid()
        else:
            probability = clean
        if step+1<len(times):
            alpha,beta = signal(t),signal(times[step+1])
            residual = (volume-alpha.sqrt()*(clean*2-1))/(1-alpha).sqrt()
            volume = beta.sqrt()*(probability*2-1)+(1-beta).sqrt()*residual
    return probability.cpu().numpy()


def evaluate(path,out,models,seed,count,device):
    net,n = load(path,device)
    out.mkdir(parents=True,exist_ok=True)
    overview=[]
    controls = [('plain',0.),('light-weak',.16),('light-medium',.41),('light-strong',.80)]
    for model in models:
        info = json.loads(model.with_suffix('.json').read_bytes())
        with np.load(model) as data:
            source = torch.from_numpy(data['targets'].astype(np.float32))[None]
        held = torch.nn.functional.interpolate(source,size=(n,n),mode='bilinear',align_corners=True)[0]>=.50
        aim = held.numpy()
        turns = info['moves']
        if [move[:2] for move in turns]!=[[1,-1],[1,1]]:
            raise ValueError('This diffusion was trained on one front rotation then one rear rotation.')
        fit = info.get('fit_tilt',(0.,0.))
        rays = light_rays(n,turns,fit)
        spec = dict(info,n=n,fit_tilt=fit,checkpoints=[0,1,2])
        patch = held.float().to(device)[None].repeat(count,1,1,1)
        signs = torch.tensor([x[2] for x in turns],device=device)[None].repeat(count,1)
        slopes = torch.as_tensor(np.tan(np.deg2rad(fit)),dtype=torch.float32,device=device)[None].repeat(count,1)
        scene = model.parent.name
        options=[]
        for label,param in controls:
            trials = diffuse(net,patch,signs,slopes,seed,param,30)
            raw = []
            for k,density in enumerate(trials):
                proposed = from_grid(density)
                solid = proposed>=.50
                described,_ = diagnostics(solid,rays,aim,None,n)
                raw.append((described['wall_min'],k,proposed,described))
            raw.sort(key=lambda row:row[0],reverse=True)
            _,winner,proposal,shape = raw[0]
            if np.any(proposal>=.5):
                record_file(out,scene,label,proposal>=.5,rays,aim,spec,n)
            allow = compatible(rays,aim,0.)
            repaired = repair(rays,aim,allow,proposal,.45,n)
            full,_ = diagnostics(repaired,rays,aim,None,n)
            record_file(out,scene,label+'-exact',repaired,rays,aim,spec,n)
            options.append(dict(condition=label,weight=param,selected_index=winner,raw=shape,exact=full,
                                per_seed=[row[3] for row in sorted(raw,key=lambda row:row[1])]))
            print(scene,label,'direct minimum',shape['wall_min'],'repaired minimum',full['wall_min'],flush=True)
        overview.append(dict(model=str(model),conditions=options))
    results=dict(checkpoint=str(path),seed=seed,samples=count,targets=overview)
    (out/'guidance-comparison.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('models',nargs='+',type=Path)
    p.add_argument('--seed',type=int,default=16411)
    p.add_argument('--samples',type=int,default=8)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    a=p.parse_args()
    evaluate(a.checkpoint,a.out,a.models,a.seed,a.samples,a.device)
