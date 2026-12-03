"""Train a small diffusion prior that generates all three solid volumes directly."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_layers import generated_layers, signal


def quarter_turn(volume, turns, layer, invert=False):
    chunks = list(volume.chunk(3,dim=-3))
    prior = chunks[layer]
    direction = (turns[:,layer//2] > 0) ^ invert
    chunks[layer] = torch.where(direction[:,None,None,None],prior.rot90(-1,(-2,-1)),
                                prior.rot90(1,(-2,-1)))
    return torch.cat(chunks,dim=-3)


def lighting_grid(size, slopes, inverse=False):
    axes = torch.linspace(-1,1,size,device=slopes.device,dtype=slopes.dtype)
    y,row,x = torch.meshgrid(axes,axes,axes,indexing='ij')
    direction = -1 if inverse else 1
    dx,dz = slopes[:,None,None,None,:].unbind(dim=-1)
    along = y[None].expand(len(slopes),-1,-1,-1)
    return torch.stack((x+direction*along*dx,row-direction*along*dz,along),dim=-1)


def all_views(material, turns, lighting, soft=False):
    front = quarter_turn(material,turns,0)
    rear = quarter_turn(front,turns,2)
    positions = torch.stack((material,front,rear),dim=1)
    opacity = F.grid_sample(positions,lighting,mode='bilinear',align_corners=True)
    if soft:
        return 1-torch.exp(torch.log1p(-.89*opacity).sum(dim=2))
    return opacity.amax(dim=2)


def backprojection(walls, turns, lighting):
    transmitted = walls[:,:,None].expand(-1,-1,walls.shape[-1],-1,-1)
    warped = F.grid_sample(transmitted,lighting,mode='bilinear',align_corners=True)
    a,b,c = warped.unbind(dim=1)
    b = quarter_turn(b,turns,0,invert=True)
    c = quarter_turn(quarter_turn(c,turns,2,invert=True),turns,0,invert=True)
    return torch.stack((a,b,c),dim=1)


def load_bank(path,size,device):
    if path is None:
        return None
    bank=torch.from_numpy(np.load(path).astype(np.float32)).to(device)
    if bank.ndim!=3 or bank.shape[-2]!=bank.shape[-1] or len(bank)==0:
        raise ValueError('The mask bank must contain a nonempty stack of square images.')
    if bank.shape[-1]!=size:
        bank=F.interpolate(bank[:,None],size=(size,size),mode='bilinear',align_corners=True)[:,0]
    return bank


def sculptures(batch,size,device,random,bank=None,spread=.58):
    shape,turns = generated_layers(batch,size,device,random,varied=True)
    span = size // 3
    coordinate = torch.linspace(-1.,1.,size,device=device)
    row,col = torch.meshgrid(coordinate,coordinate,indexing='ij')
    d = torch.linspace(-1,1,span,device=device)[None,None,:,None,None]

    def numbers(channels=1):
        return torch.rand((batch,3,channels,1,1),device=device,generator=random)

    if bank is not None:
        sample = torch.randint(len(bank),(batch,3),device=device,generator=random)
        heading = numbers().reshape(-1,1,1)*torch.pi*2
        radius = .96+.45*numbers().reshape(-1,1,1)
        shift = .26*(numbers(2).reshape(-1,2)-.50)
        turn = torch.cat((heading.cos()*radius,-heading.sin()*radius,heading.sin()*radius,
                          heading.cos()*radius),dim=1).reshape(-1,2,2)
        affine = torch.cat((turn,shift[:,:,None]),dim=2)
        placed = F.affine_grid(affine,(batch*3,1,size,size),align_corners=True)
        molded = F.grid_sample(bank[sample].reshape(-1,1,size,size),placed,align_corners=True)
        use = numbers().squeeze(2)>.44
        shape = torch.where(use,molded.reshape(batch,3,size,size)>=.50,shape.bool()).float()
    u,v = col[None,None,None],row[None,None,None]
    phase = numbers()*6.28
    length = 1.4+2.6*numbers()
    bend = (u*length+v*1.2+phase).sin()*(v*(1.5+numbers())-.7*u).cos()
    tilt = (numbers(2)-.5)*.67
    loft = .51*bend+tilt[:,:,:1]*u+tilt[:,:,1:]*v
    belly = (.25+.19*numbers())+(.08+.18*numbers())*(u*2.2-v*1.6+phase).cos()
    body = ((d-loft).abs()<=belly) & shape[:,:,None].bool()
    material = body.flatten(1,2).float()
    light = (torch.rand((batch,2),device=device,generator=random)-.5)*spread
    return material,turns,light


def unit(width):
    return nn.Sequential(nn.GroupNorm(4,width),nn.SiLU(),nn.Conv3d(width,width,3,padding=1),
                         nn.GroupNorm(4,width),nn.SiLU(),nn.Conv3d(width,width,3,padding=1))


class VolumeDiffusion(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.enter = nn.Conv3d(4,width,3,padding=1)
        self.embed = nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width))
        self.high = unit(width)
        self.down = nn.Conv3d(width,2*width,3,stride=2,padding=1)
        self.intermediate = unit(2*width)
        self.deep = nn.Conv3d(2*width,3*width,3,stride=2,padding=1)
        self.core = unit(3*width)
        self.raise1 = nn.Conv3d(3*width,2*width,3,padding=1)
        self.raise2 = nn.Conv3d(2*width,width,3,padding=1)
        self.finish = nn.Sequential(unit(width),nn.GroupNorm(4,width),nn.SiLU(),nn.Conv3d(width,1,3,padding=1))

    def forward(self,x,condition,slopes,t):
        time = t[:,None]
        harmonic = torch.cat((time,(torch.pi*time).sin(),(torch.pi*time).cos(),slopes),dim=1)
        high = self.enter(torch.cat((x[:,None],condition*2-1),dim=1))
        high = high+self.embed(harmonic)[:,:,None,None,None]
        high = high+self.high(high)
        medium = self.down(high)
        medium = medium+self.intermediate(medium)
        low = self.deep(medium)
        low = low+self.core(low)
        medium = medium+self.raise1(F.interpolate(low,size=medium.shape[-3:],mode='trilinear',align_corners=False))
        high = high+self.raise2(F.interpolate(medium,size=high.shape[-3:],mode='trilinear',align_corners=False))
        return self.finish(high)[:,0]


@torch.inference_mode()
def sample(model, walls, turns, slopes, seed, steps):
    random = torch.Generator(device=walls.device).manual_seed(seed)
    condition = backprojection(walls,turns,lighting_grid(walls.shape[-1],slopes,inverse=True))
    start = condition[:,0]
    density = torch.randn(start.shape,device=walls.device,generator=random)
    schedule = torch.linspace(.991,.009,steps,device=walls.device)
    for i,t in enumerate(schedule):
        with torch.autocast(device_type=walls.device.type,dtype=torch.bfloat16,enabled=walls.is_cuda):
            clean = model(density,condition,slopes,t.expand(len(walls))).float().sigmoid()
        if i+1 < len(schedule):
            prediction = clean*2-1
            a,b = signal(t),signal(schedule[i+1])
            noise = (density-a.sqrt()*prediction)/(1-a).sqrt()
            density = b.sqrt()*prediction+(1-b).sqrt()*noise
    return clean


def intersection_iou(first,second,dims):
    return (first&second).sum(dim=dims)/(first|second).sum(dim=dims).clamp_min(1)


def approximate_targets(walls,random,fraction):
    """Allow the three inputs to disagree without teaching the model to copy their defects."""
    batch,count,size,_ = walls.shape
    device = walls.device
    high = F.max_pool2d(walls,3,stride=1,padding=1)
    low = -F.max_pool2d(-walls,3,stride=1,padding=1)
    selective = torch.rand((batch,count,1,1),device=device,generator=random)
    modified = torch.where(selective<fraction*.30,high,
                           torch.where(selective>1-fraction*.23,low,walls))
    markers = torch.rand((batch,count,4,4),device=device,generator=random)
    moderate = F.interpolate(markers,size=(size,size),mode='bicubic',align_corners=True)
    additions = (moderate>.82)&high.bool()
    suppression = (moderate<.14)&~low.bool()
    scratch = torch.where(additions,1.,torch.where(suppression,0.,modified))
    both = (selective>.30)&(selective<.30+fraction*.42)
    return torch.where(both,scratch,modified)


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random = torch.Generator(device=device).manual_seed(args.seed+1)
    validation = torch.Generator(device=device).manual_seed(args.seed+30011)
    model = VolumeDiffusion(args.width).to(device)
    if device.type=='cuda':
        torch.set_float32_matmul_precision('high')
        model.to(memory_format=torch.channels_last_3d)
    adam = torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam,args.steps,eta_min=.00015)
    hold,actions,light = sculptures(args.validation,args.grid,device,validation)
    bank = None
    if args.bank:
        bank = torch.from_numpy(np.load(args.bank).astype(np.float32)).to(device)
        if bank.ndim!=3 or bank.shape[1:]!=(args.grid,args.grid):
            raise ValueError('Image masks must have the same height and width as the projected room.')
    held_grid = lighting_grid(args.grid,light)
    expected = all_views(hold,actions,held_grid)>=.50
    args.out.mkdir(parents=True,exist_ok=True)
    report = dict(grid=args.grid,seed=args.seed,width=args.width,batch=args.batch,iterations=args.steps,
                  physics_weight=args.physics,heldout=args.validation,
                  training_mask_bank=str(args.bank) if args.bank else None,
                  silhouette_approximation=args.approximate,training_light_spread=args.light_spread,history=[])
    start = time.perf_counter()
    best = -1.
    for step in range(1,args.steps+1):
        material,turns,slopes = sculptures(args.batch,args.grid,device,random,bank,args.light_spread)
        grid = lighting_grid(args.grid,slopes)
        walls = (all_views(material,turns,grid)>=.50).float()
        provided = approximate_targets(walls,random,args.approximate) if args.approximate else walls
        lifted = backprojection(provided,turns,lighting_grid(args.grid,slopes,inverse=True))
        t = torch.rand(args.batch,device=device,generator=random)*.98+.01
        alpha = signal(t)[:,None,None,None]
        dust = torch.randn(material.shape,device=device,generator=random)
        noisy = alpha.sqrt()*(material*2-1)+(1-alpha).sqrt()*dust
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            logits = model(noisy,lifted,slopes,t)
        logits = logits.float()
        occupancy = F.binary_cross_entropy_with_logits(logits,material,reduction='none')
        occupancy = (occupancy*(1+2*material)).mean()
        fitness = logits.new_tensor(0.)
        if args.physics:
            folded = all_views(logits.sigmoid(),turns,grid,soft=True)
            fitness = F.binary_cross_entropy(folded.clamp(1e-5,1-1e-5),walls)
        loss = occupancy + args.physics*fitness
        adam.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),2.)
        adam.step()
        schedule.step()
        if step==1 or step%args.log_every==0 or step==args.steps:
            proposal = torch.cat([sample(model,expected[i:i+8].float(),actions[i:i+8],light[i:i+8],args.seed+i+71,16)
                                  for i in range(0,args.validation,8)])>=.5
            found = all_views(proposal.float(),actions,held_grid)>=.50
            wall = intersection_iou(found,expected,(-2,-1))
            mesh = intersection_iou(proposal,hold.bool(),(-3,-2,-1))
            entry = dict(step=step,loss=float(loss.detach()),geometry_iou=float(mesh.mean()),
                         wall_iou=float(wall.mean()),worst_wall_iou=float(wall.min(1).values.mean()),
                         elapsed_seconds=time.perf_counter()-start)
            report['history'].append(entry)
            print(json.dumps(entry),flush=True)
            score = .55*entry['worst_wall_iou']+.45*entry['geometry_iou']
            if best<score:
                best = score
                torch.save(dict(model=model.state_dict(),width=args.width,grid=args.grid,step=step),args.out/'best.pt')
            (args.out/'training.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    torch.save(dict(model=model.state_dict(),width=args.width,grid=args.grid,step=args.steps),args.out/'last.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--grid',type=int,default=27)
    parser.add_argument('--width',type=int,default=16)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--validation',type=int,default=48)
    parser.add_argument('--steps',type=int,default=3800)
    parser.add_argument('--log-every',type=int,default=400)
    parser.add_argument('--seed',type=int,default=14101)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--physics',type=float,default=.55)
    parser.add_argument('--bank',type=Path)
    parser.add_argument('--approximate',type=float,default=0.)
    parser.add_argument('--light-spread',type=float,default=.58)
    config = parser.parse_args()
    if config.grid%3 or config.width%4:
        parser.error('Grid must contain three equal depth slabs, and width must be a multiple of four.')
    if not 0.<=config.approximate<=1.:
        parser.error('Approximation probability must be between zero and one.')
    if not 0.05<=config.light_spread<=1.3:
        parser.error('Light spread represents the range of tangent slopes.')
    train(config)
