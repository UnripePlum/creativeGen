"""Train conditional 3D diffusion on the same mixed-axis quarter turns as the artwork."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from search import lattice, move
from train_layers import signal
from train_volumes import VolumeDiffusion, approximate_targets, intersection_iou, lighting_grid, load_bank, sculptures


LEGAL = list(product(range(3),(-1,0,1),(-1,1)))
FIELD_SLOPE = 9.


def remap(n,route,anchors):
    middle = n//2
    grid = lattice(n)
    grid = grid.reshape((n,n,n,3)).transpose(1,2,0,3)[:,::-1].reshape(-1,3)
    state = grid.copy()
    answer = []
    for tick in range(len(route)+1):
        if tick in anchors:
            mapped = np.ravel_multi_index((state[:,1]+middle,middle-state[:,2],state[:,0]+middle),(n,n,n))
            answer.append(mapped)
        if tick<len(route):
            state = move(state,n,route[tick])
    forward = np.array(answer,dtype=np.int32)
    return forward,np.argsort(forward,axis=1).astype(np.int32)


def corpus(n,seed,count,max_turns):
    random = np.random.default_rng(seed)
    records=[]
    for _ in range(count):
        length = int(random.integers(2,max_turns+1))
        route = [(1,-1,int(random.choice((-1,1))))]
        for i in range(1,length):
            legal = [a for a in LEGAL if a[:2]!=route[-1][:2]]
            action = (1,1,int(random.choice((-1,1)))) if i==1 else legal[int(random.integers(len(legal)))]
            route.append(action)
        anchors = (0,int(random.integers(1,length)),length)
        fwd,rev = remap(n,route,anchors)
        records.append((route,anchors,fwd,rev))
    return records


def indices(batch,device):
    return tuple(torch.from_numpy(np.stack(values)).to(device=device,dtype=torch.long)
                 for values in zip(*[(record[2],record[3]) for record in batch]))


def projections(body,backward,coordinates,soft=False):
    n = body.shape[-1]
    batch = len(body)
    moved = torch.gather(body.reshape(batch,1,-1).expand(-1,3,-1),dim=2,index=backward)
    material = moved.reshape(batch,3,n,n,n)
    value = F.grid_sample(material,coordinates,mode='bilinear',align_corners=True)
    if soft:
        return -torch.expm1(torch.log1p(-.87*value).sum(dim=2))
    return value.amax(dim=2)


def lift_shadow(observed,forward,coordinate):
    batch,count,n,_ = observed.shape
    thick = observed[:,:,None].expand(-1,-1,n,-1,-1)
    xz = F.grid_sample(thick,coordinate,mode='bilinear',align_corners=True)
    return torch.gather(xz.flatten(2),dim=2,index=forward).reshape(batch,count,n,n,n)


def guided_opacity(prediction,aim,backward,coordinates,weight):
    logits=prediction.clamp(-9,9).detach()
    reference=prediction.sigmoid()
    for _ in range(2):
        with torch.enable_grad():
            estimate=logits.detach().requires_grad_(True)
            volume=estimate.sigmoid()
            rendered=projections(volume,backward,coordinates)
            overlap=(rendered*aim).sum((-2,-1))
            union=(rendered+aim-rendered*aim).sum((-2,-1))
            fidelity=(overlap+.1)/(union+.1)
            smoothness=sum(volume.diff(dim=dim).square().flatten(1).mean(1) for dim in (-1,-2,-3))
            drift=(volume-reference).square().flatten(1).mean(1)
            loss=1-fidelity.mean(1)+.3*(1-fidelity.min(1).values)+.10*smoothness+.085*drift
            gradient,=torch.autograd.grad(loss.sum(),estimate)
        scale=gradient.square().flatten(1).mean(1).sqrt().clamp_min(1e-6)
        logits=logits-weight*(gradient/scale[:,None,None,None]).clamp(-3.,3.)
    return logits.sigmoid()


def signed_band(geometry,passes=4):
    """Truncated distance in the voxel neighborhood with negative values in air."""
    inside=geometry[:,None]
    outside=1.-inside
    positive=torch.zeros_like(inside)
    negative=torch.zeros_like(outside)
    for pass_id in range(passes):
        positive+=inside
        negative+=outside
        if pass_id+1<passes:
            inside=1-F.max_pool3d(F.pad(1-inside,(1,)*6,value=1.),3,stride=1)
            outside=1-F.max_pool3d(F.pad(1-outside,(1,)*6,value=0.),3,stride=1)
    return ((positive-negative)/passes)[:,0]


@torch.no_grad()
def synthesize(net,aim,forward,slopes,seed,steps,guidance=0.):
    generator = torch.Generator(device=aim.device).manual_seed(seed)
    condition = lift_shadow(aim,forward,lighting_grid(aim.shape[-1],slopes,inverse=True))
    if guidance:
        backward=torch.argsort(forward,dim=-1)
        coordinates=lighting_grid(aim.shape[-1],slopes)
    volume=torch.randn(condition[:,0].shape,generator=generator,device=aim.device)
    time = torch.linspace(.991,.009,steps,device=aim.device)
    signed=getattr(net,'signed_field',False)
    for i,instant in enumerate(time):
        with torch.autocast(device_type=aim.device.type,dtype=torch.bfloat16,enabled=aim.is_cuda):
            logits = net(volume,condition,slopes,instant.expand(len(volume))).float()
        latent=logits.tanh() if signed else None
        physical=FIELD_SLOPE*latent if signed else logits
        clean=physical.sigmoid()
        corrected=clean
        if guidance and i>2:
            corrected=guided_opacity(physical,aim,backward,coordinates,guidance*(.30+.70*(1-float(instant))))
        if i+1<len(time):
            now,next_time = signal(instant),signal(time[i+1])
            estimated = latent if signed else clean*2-1
            revised=(corrected.logit(eps=1e-5)/FIELD_SLOPE).clamp(-1.,1.) if signed and guidance and i>2 else estimated
            if not signed:
                revised=corrected*2-1
            noise = (volume-now.sqrt()*estimated)/(1-now).sqrt()
            volume = next_time.sqrt()*revised+(1-next_time).sqrt()*noise
    return corrected


def run(args):
    device=torch.device(args.device)
    torch.manual_seed(args.seed)
    noise = torch.Generator(device=device).manual_seed(args.seed+1)
    validation = torch.Generator(device=device).manual_seed(args.seed+8137)
    shuffle = np.random.default_rng(args.seed+781)
    n = args.grid
    start = time.perf_counter()
    routes = corpus(n,args.seed+12,args.routes,args.moves)
    independent = corpus(n,args.seed+23,args.validation,args.moves)
    print('Prepared',len(routes), 'training recipes and',len(independent),'held-out recipes.',flush=True)
    net = VolumeDiffusion(args.width).to(device)
    net.signed_field=args.signed_field
    if device.type=='cuda':
        torch.set_float32_matmul_precision('high')
        net.to(memory_format=torch.channels_last_3d)
    bank = load_bank(args.bank,n,device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.00116,weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps,eta_min=.00013)
    observed,_,light = sculptures(args.validation,n,device,validation,spread=.72)
    held_fw,held_rev = indices(independent,device)
    held_guides = lighting_grid(n,light)
    expected = projections(observed,held_rev,held_guides)>=.50
    report = dict(**{key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},
                  light_slope_spread=.72,record=[])
    args.out.mkdir(parents=True,exist_ok=True)
    best=-1.
    for step in range(1,args.steps+1):
        recipes = [routes[i] for i in shuffle.integers(len(routes),size=args.batch)]
        fw,rev = indices(recipes,device)
        solid,_,slopes = sculptures(args.batch,n,device,noise,bank,spread=.72)
        tilt = lighting_grid(n,slopes)
        walls=(projections(solid,rev,tilt)>=.50).float()
        targets = approximate_targets(walls,noise,args.approximation) if args.approximation else walls
        constraint = lift_shadow(targets,fw,lighting_grid(n,slopes,inverse=True))
        time_step = torch.rand(args.batch,device=device,generator=noise)*.98+.01
        a=signal(time_step)[:,None,None,None]
        phase = torch.randn(solid.shape,device=device,generator=noise)
        original=signed_band(solid) if args.signed_field else solid*2-1
        x=a.sqrt()*original+(1-a).sqrt()*phase
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            prediction=net(x,constraint,slopes,time_step).float()
        physical=FIELD_SLOPE*prediction.tanh() if args.signed_field else prediction
        loss = (F.binary_cross_entropy_with_logits(physical,solid,reduction='none')*(1+2*solid)).mean()
        if args.signed_field:
            loss+=1.45*(F.smooth_l1_loss(prediction.tanh(),original,reduction='none')*(1+.85*solid)).mean()
        if args.physics:
            coverage=projections(physical.sigmoid(),rev,tilt,soft=True)
            loss += args.physics*F.binary_cross_entropy(coverage.clamp(1e-5,1-1e-5),walls)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        optimizer.step()
        schedule.step()
        if step==1 or step%args.log==0 or step==args.steps:
            predictions = torch.cat([synthesize(net,expected[i:i+8].float(),held_fw[i:i+8],light[i:i+8],
                                                args.seed+877+i,18) for i in range(0,len(expected),8)])>=.50
            compared = projections(predictions.float(),held_rev,held_guides)>=.50
            shape = intersection_iou(predictions,observed.bool(),(-3,-2,-1)).mean()
            shadow = intersection_iou(compared,expected,(-2,-1))
            row=dict(step=step,loss=float(loss.detach()),heldout_volume=float(shape),
                     heldout_wall=float(shadow.mean()),heldout_worst_wall=float(shadow.min(1).values.mean()),
                     elapsed=time.perf_counter()-start)
            key=.5*row['heldout_volume']+.5*row['heldout_worst_wall']
            if key>best:
                best=key
                torch.save(dict(model=net.state_dict(),width=args.width,grid=n,step=step,mixed=True,
                                signed_field=args.signed_field),args.out/'best.pt')
            report['record'].append(row)
            (args.out/'training.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(json.dumps(row),flush=True)
    torch.save(dict(model=net.state_dict(),width=args.width,grid=n,step=args.steps,mixed=True,
                    signed_field=args.signed_field),args.out/'last.pt')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--grid',type=int,default=33)
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--log',type=int,default=500)
    p.add_argument('--routes',type=int,default=192)
    p.add_argument('--moves',type=int,default=9)
    p.add_argument('--validation',type=int,default=40)
    p.add_argument('--seed',type=int,default=20143)
    p.add_argument('--physics',type=float,default=.23)
    p.add_argument('--approximation',type=float,default=.28)
    p.add_argument('--bank',type=Path)
    p.add_argument('--signed-field',action='store_true')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    arguments=p.parse_args()
    if arguments.grid%6!=3 or arguments.width%4 or arguments.moves<2:
        p.error('Use an odd grid divisible by three, a width divisible by four, and at least two moves.')
    run(arguments)
