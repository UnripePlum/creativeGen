"""Optimize fixed slot pigments on true triangle ray lengths and held color masks."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from color_turn_visibility import evaluate, save_graphic
from continuous import volume_surface
from fit_pigments import ray_lengths
from optical_depth import thickness
from render import transform
from search import layer_mask


def depth_basis(points,n,tilt):
    faces,normal,_,tags=volume_surface(points,n,.095,.78,protect_thin=True)
    slots,inverse=np.unique(tags,axis=0,return_inverse=True)
    onehot=np.eye(len(slots),dtype=np.float32)[inverse]
    slope=np.tan(np.deg2rad(tilt))
    basis=[]
    poses=list(product(range(4),repeat=3))
    for depth in (-1,0,1):
        zone=layer_mask(tags,n,1,depth)
        piece,orient=faces[zone],normal[zone]
        indices=np.arange(len(piece)*4).reshape(-1,4)[:,:3]
        rotations=[]
        for step in range(4):
            modeled,rotated=transform(piece,orient,np.ones(len(piece),dtype=bool),1,np.pi*step/2)
            coords=modeled.reshape(-1,3)
            light=np.column_stack((coords[:,0]-slope[0]*coords[:,1]+n//2,
                                   n//2-coords[:,2]+slope[1]*coords[:,1],coords[:,1]))
            tris=coords[indices]
            normals=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
            back=np.einsum('ij,ij->i',normals,rotated)<0
            path=thickness(light,indices,back,n,weights=onehot[zone])
            rotations.append(np.maximum(path,0)/(2.2*n))
        basis.append(np.stack(rotations))
    paths=np.array([sum(basis[layer][turn] for layer,turn in enumerate(pose)) for pose in poses])
    edges=[]
    for i,angles in enumerate(poses):
        for layer in range(3):
            update=list(angles)
            update[layer]=(update[layer]+1)%4
            edges.append((i,poses.index(tuple(update)),layer))
    return slots,paths,np.array(edges)


def recipes(rays,stages,edges,base,iterations,device):
    coefficients=torch.from_numpy(base).float().to(device)
    incoming=torch.from_numpy(rays).float().to(device)
    named=torch.from_numpy(stages).float().to(device)
    source,dest,axis=torch.from_numpy(edges).to(device).T
    edge_source,edge_dest=source[axis==2],dest[axis==2]
    occupied = named.sum(-1)>.010
    border=np.stack([field&~ndimage.binary_erosion(field) for field in occupied.cpu().numpy()])
    edge=torch.from_numpy(border).to(device)
    luma=torch.tensor([.2126,.7152,.0722],device=device)
    for name,shadow_goal,depth_focus in (('ink',.36,.12),('balanced',.48,.34),('depth',.55,.59)):
        weights=torch.nn.Parameter(coefficients.log())
        adam=torch.optim.Adam([weights],lr=.026)
        trace=[]
        for step in range(1,iterations+1):
            pigment=weights.exp().clamp(3,145)
            cast=torch.exp(-named@pigment)
            luminance=cast@luma
            chroma=cast.amax(-1)-cast.amin(-1)
            central=F.relu(luminance[occupied]-shadow_goal).square().mean()
            contour=F.relu(luminance[edge]-shadow_goal-.11).square().mean()
            tinted=F.relu(.195-chroma[occupied]).square().mean()
            representation=((weights-coefficients.log()).square()).mean()
            atlas=torch.exp(-incoming@pigment)
            delta=(atlas[edge_source]-atlas[edge_dest]).abs().amax(-1)
            changed=(torch.sigmoid(90*(delta-.075))-torch.sigmoid(delta.new_tensor(-6.75))).sum((1,2))
            weak=-torch.logsumexp(-changed/22,dim=0)*22
            reward=(.62*weak+.38*changed.mean())/130
            cost=central+.66*contour+.85*tinted+.055*representation-depth_focus*reward
            adam.zero_grad(set_to_none=True)
            cost.backward()
            adam.step()
            if step in (1,iterations) or step%50==0:
                event=dict(step=step,loss=float(cost.detach()),edge_luminance=float(luminance[edge].mean().detach()),
                           minimum_rear_changes=float(changed.min().detach()))
                trace.append(event)
        yield name,weights.detach().exp().clamp(3,145).cpu().numpy(),trace


def optimize(model,pigment,out,steps,device):
    info=json.loads(model.with_suffix('.json').read_bytes())
    n=info['n']
    tilt=(.65,.55)
    with np.load(model) as data:
        shape=data['points']
    slots,paths,edges=depth_basis(shape,n,tilt)
    other,named=ray_lengths(shape,n,info['moves'],info['checkpoints'],tilt,.78,.095,True)
    np.testing.assert_array_equal(slots,other)
    stages=named/2.2
    original=json.loads(pigment.read_bytes())
    lookup={tuple(row['slot']):row['optical_absorption'] for row in original['materials']}
    seed=np.asarray([lookup[tuple(slot)] for slot in slots],dtype=np.float32)
    out.mkdir(parents=True,exist_ok=True)
    all_cases=[]
    for name,values,trace in [('original',seed,[]),*recipes(paths,stages,edges,seed,steps,device)]:
        rank,audit,actual=evaluate(paths,values,edges)
        color=np.exp(-stages@values)
        luma=color@np.array([.2126,.7152,.0722])
        occupied=stages.sum(-1)>.010
        edge=np.stack([field&~ndimage.binary_erosion(field) for field in occupied])
        audit.update(palette=name,rank=rank,mean_anchor_brightness=float(luma[occupied].mean()),
                     mean_edge_brightness=float(luma[edge].mean()),trace=trace,
                     named_gray_brightness=[float(img[at].mean()) for img,at in zip(luma,occupied)])
        materials=[dict(slot=slot.tolist(),optical_absorption=entry.tolist()) for slot,entry in zip(slots,values)]
        payload=dict(measure=audit,materials=materials,geometry='same signed mesh',light_tilt=tilt)
        (out/f'{name}.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
        rear=edges[edges[:,2]==2]
        contrast=np.abs(actual[rear[:,0]]-actual[rear[:,1]]).max(axis=-1)
        weakest=np.argsort((contrast>.075).sum(axis=(1,2)))[:3]
        save_graphic(actual,rear[weakest],out/f'{name}-rear.jpg')
        all_cases.append(audit)
        print(name,{k:v for k,v in audit.items() if k!='trace'},flush=True)
    (out/'tradeoff.json').write_text(json.dumps(all_cases,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('pigment',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--steps',type=int,default=230)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=parser.parse_args()
    optimize(args.model,args.pigment,args.out,args.steps,args.device)
