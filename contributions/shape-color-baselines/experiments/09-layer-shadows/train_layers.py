"""Train a small conditional diffusion model on authored procedural layer masks."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F


def optical_layers(parts, turns):
    """Apply an independent front turn and then a rear turn around the beam axis."""
    a,b,c = parts.unbind(dim=1)
    front = torch.where(turns[:,0,None,None]>0,a.rot90(-1,(1,2)),a.rot90(1,(1,2)))
    back = torch.where(turns[:,1,None,None]>0,c.rot90(-1,(1,2)),c.rot90(1,(1,2)))
    return torch.stack((1-(1-a)*(1-b)*(1-c),1-(1-front)*(1-b)*(1-c),1-(1-front)*(1-b)*(1-back)),dim=1)


def generated_layers(count,size,device,random,varied=False):
    """Generate overlapping curved forms with hollow and filled silhouettes."""
    side = torch.linspace(-1,1,size,device=device)
    v,u = torch.meshgrid(side,side,indexing="ij")

    def rand(*suffix):
        return torch.rand((count,3,*suffix,1,1),device=device,generator=random)

    cx,cy = (rand(2).unbind(dim=2))
    x,y = u-(cx-.5)*.50,v-(cy-.5)*.50
    azimuth = rand()*2*math.pi
    X = x*azimuth.cos()+y*azimuth.sin()
    Y = -x*azimuth.sin()+y*azimuth.cos()
    sx = .27+.30*rand()
    sy = sx*(.54+.62*rand())
    theta = torch.atan2(Y/sy,X/sx)
    distortion = (1+.24*rand()*(3*theta+6.28*rand()).cos()
                  +.23*rand()*(2*theta+6.28*rand()).sin()
                  +.13*rand()*(5*theta+6.28*rand()).cos())
    primary = (X/sx)**2+(Y/sy)**2 < distortion**2

    # A warped teardrop or stalk attaches to the central mass in one mode.
    bend = .16+.77*rand()
    stem = ((X-.15-.17*rand()+bend*Y**2)**2/(.09+.12*rand())**2
            +(Y+.18*rand())**2/(.34+.22*rand())**2 < 1)
    shell = primary|(stem&(rand()>.38))
    opening = ((X+.22*(rand()-.50))**2/(.10+.21*rand())**2
               +(Y-.16*(rand()-.50))**2/(.09+.19*rand())**2 < 1)
    void = opening&(rand()>.49)
    corner = (X+Y*.68>.04+.36*rand())&(rand()>.80)
    clips = shell&~void&~corner

    # Vary occupancy around a common hub while keeping all images on the lattice.
    tails = ((X-.25)**2/.29**2+(Y+.09)**2/.065**2<1)&(rand()>.82)
    result = (clips|tails).float()
    if varied:
        radius = torch.hypot(X,Y)
        heading = torch.atan2(Y,X)
        fingers = (3+torch.floor(rand()*5))*(heading+.47*radius*radius)
        coast = (.39+.23*rand())*(.88+.18*(2*heading).sin())
        reach = fingers.cos()>(.58+.18*radius)
        frond = (radius<coast)&(reach|(radius<.16+.09*rand()))

        outer = (X/(.34+.23*rand()))**2+(Y/(.26+.20*rand()))**2<1
        cavity = ((X-.19)/( .35+.20*rand()))**2+((Y+.15)/(.22+.19*rand()))**2<1
        arc = outer&~cavity

        upper = .32+.21*rand()
        lower = .23+.08*rand()
        widths = .08+.37*(upper-Y)/(upper+lower)
        sail = (Y>=-lower)&(Y<upper)&(torch.abs(X-(Y+.18)*.29)<widths)
        gap = (X>.005)&(X<.075+.11*(upper-Y))&(Y>-.16)
        wings = (((X-.25)**2/.31**2+(Y+X*.45+.04)**2/.19**2<1.) |
                 ((X+.25)**2/.31**2+(Y-X*.45+.04)**2/.19**2<1.))
        wings &= (Y<.09+.09*(X*12).cos())|(X.abs()<.12)
        style = rand()
        result = torch.where(style<.2,frond,torch.where(style<.4,arc,
                            torch.where(style<.6,sail&~gap,torch.where(style<.80,wings,result.bool())))).float()
    turns = torch.where(torch.rand((count,2),device=device,generator=random)>.5,1,-1)
    return result,turns


def block(channels):
    return nn.Sequential(nn.Conv2d(channels,channels,3,padding=1),nn.GroupNorm(8,channels),nn.SiLU(),
                         nn.Conv2d(channels,channels,3,padding=1),nn.GroupNorm(8,channels))


class LayerDiffusion(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.first = nn.Conv2d(12,width,3,padding=1)
        self.level = block(width)
        self.down = nn.Conv2d(width,2*width,3,stride=2,padding=1)
        self.middle = block(2*width)
        self.further = nn.Conv2d(2*width,3*width,3,stride=2,padding=1)
        self.deep = block(3*width)
        self.up = nn.Conv2d(3*width,2*width,3,padding=1)
        self.back = nn.Conv2d(2*width,width,3,padding=1)
        self.out = nn.Conv2d(width,3,3,padding=1)

    def forward(self,noisy,condition,turns,t):
        t = t[:,None]
        scalar = torch.cat((turns.float(),torch.sin(math.pi*t),torch.cos(math.pi*t),
                            torch.sin(3*math.pi*t),torch.cos(3*math.pi*t)),dim=1)
        field = scalar[:,:,None,None].expand(-1,-1,*noisy.shape[-2:])
        first = self.first(torch.cat((noisy,condition*2-1,field),dim=1))
        first = F.silu(first+self.level(first))
        middle = self.down(first)
        middle = F.silu(middle+self.middle(middle))
        deep = self.further(middle)
        deep = F.silu(deep+self.deep(deep))
        recovered = F.silu(middle+self.up(F.interpolate(deep,middle.shape[-2:],mode="bilinear",align_corners=False)))
        fine = F.silu(first+self.back(F.interpolate(recovered,first.shape[-2:],mode="bilinear",align_corners=False)))
        return self.out(fine)


def signal(t):
    return torch.cos((.008+t)/(1.008)*math.pi/2).square().clamp(1e-5,1-1e-5)


@torch.inference_mode()
def sample(net, targets, turns, seed, steps):
    device = targets.device
    seedgen = torch.Generator(device=device).manual_seed(seed)
    density = torch.randn(targets.shape,device=device,generator=seedgen)
    clock = torch.linspace(.995,.005,steps,device=device)
    for i,t in enumerate(clock):
        strength = signal(t)
        clean = net(density,targets,turns,t.expand(len(density))).sigmoid()
        if i+1<len(clock):
            guess = clean*2-1
            residual = (density-strength.sqrt()*guess)/(1-strength).sqrt()
            following = signal(clock[i+1])
            density = following.sqrt()*guess+(1-following).sqrt()*residual
    return clean


def iou(a,b):
    return (a&b).sum(dim=(2,3))/(a|b).sum(dim=(2,3)).clamp_min(1)


def train(out,grid,steps,batch,width,seed,device,physics,varied):
    torch.manual_seed(seed)
    random = torch.Generator(device=device).manual_seed(seed+1)
    validation = torch.Generator(device=device).manual_seed(seed+7000)
    model = LayerDiffusion(width).to(device)
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.0001)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00014)
    hold,turns = generated_layers(64,grid,device,validation,varied)
    exposed = optical_layers(hold,turns)
    out.mkdir(parents=True,exist_ok=True)
    record = dict(grid=grid,steps=steps,batch_size=batch,width=width,seed=seed,device=device,
                  data="Authored procedural curved masks",physics_weight=physics,varied_styles=varied,
                  procedural_examples=steps*batch,heldout=64,history=[])
    best = -1
    start = time.perf_counter()
    for step in range(1,steps+1):
        material,acts = generated_layers(batch,grid,device,random,varied)
        light = optical_layers(material,acts)
        t = torch.rand(batch,device=device,generator=random)*.975+.015
        alpha = signal(t)[:,None,None,None]
        noise = torch.randn(material.shape,device=device,generator=random)
        noisy = alpha.sqrt()*(material*2-1)+(1-alpha).sqrt()*noise
        logits = model(noisy,light,acts,t)
        opacity = logits.sigmoid()
        predicted = optical_layers(opacity,acts)
        area_weight = .53+1.2*material
        occupancy = (F.binary_cross_entropy_with_logits(logits,material,reduction="none")*area_weight).mean()
        wall = F.binary_cross_entropy(predicted.clamp(1e-5,1-1e-5),light)
        loss = occupancy+physics*wall
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        optimizer.step()
        plan.step()
        if step%400==0 or step==steps:
            with torch.no_grad():
                layer = torch.cat([sample(model,exposed[i:i+16],turns[i:i+16],seed+i+5,18) for i in range(0,64,16)])>.50
                physical = optical_layers(layer.float(),turns)>.50
                scores = iou(physical,exposed>.50)
                worst_view = float(scores.min(dim=1).values.mean())
                appearance = float(scores.mean())
                last = dict(step=step,loss=float(loss.detach()),heldout_mean_wall_iou=appearance,
                            heldout_mean_min_wall_iou=worst_view,elapsed_seconds=time.perf_counter()-start)
                record['history'].append(last)
                print(json.dumps(last),flush=True)
                if worst_view>best:
                    best=worst_view
                    torch.save(dict(net=model.state_dict(),grid=grid,width=width,step=step),out/"best.pt")
                (out/"training.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    torch.save(dict(net=model.state_dict(),grid=grid,width=width,step=steps),out/"last.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--grid",type=int,default=33)
    parser.add_argument("--steps",type=int,default=3200)
    parser.add_argument("--batch",type=int,default=40)
    parser.add_argument("--width",type=int,default=32)
    parser.add_argument("--seed",type=int,default=98139)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--physics",type=float,default=.58)
    parser.add_argument("--varied",action="store_true")
    args = parser.parse_args()
    if args.width%8 or args.width<8:
        parser.error("--width must be a multiple of 8")
    train(args.out,args.grid,args.steps,args.batch,args.width,args.seed,args.device,args.physics,args.varied)
