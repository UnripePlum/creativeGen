"""Produce visibly varied bodies under the same set of named wall projections."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from check_volumes import load
from connected_cover import choose_components, ray_system, trim_components
from mixed_volume_fit import draw_proposals, to_world
from organic_hull import body_stats
from search import depth_audit, lattice, poses, project


def score(volumes):
    intersection=np.count_nonzero(volumes[:,None]&volumes[None],axis=2)
    union=np.count_nonzero(volumes[:,None]|volumes[None],axis=2)
    return intersection/union


def series(checkpoint,model,out,count,preserve,guidance,seed,device):
    specs=json.loads(model.with_suffix('.json').read_bytes())
    n=specs['n']
    with np.load(model) as saved:
        body,targets,shadows=[saved[key] for key in ('points','targets','shadows')]
    net,grid=load(checkpoint,device)
    approximate=[]
    raw_scores=[]
    for start in range(0,count,8):
        batch=min(8,count-start)
        draws,fitness=draw_proposals(net,grid,shadows,specs,(.65,.55),seed+start,batch,device,guidance)
        raw_scores.extend(fitness.cpu().tolist())
        approximate.extend(to_world(draws[k:k+1],n) for k in range(batch))
    del net
    world=lattice(n)
    old=np.ravel_multi_index((body+n//2).T,(n,)*3)
    maps,required,allowed=ray_system(world,body,shadows,specs,preserve)
    components,certificate=choose_components(world,maps,required,allowed,n,30)
    plan=[]
    for candidate in np.argsort(raw_scores)[::-1][:min(18,count)]:
        profile=approximate[candidate]
        selected=trim_components(components,world,maps,required,old,n,2,profile,9.)
        compare=np.zeros_like(required)
        compare[maps[selected]]=True
        np.testing.assert_array_equal(compare,required)
        volume=np.zeros(len(world),dtype=bool)
        volume[selected]=True
        plan.append(dict(candidate=int(candidate),raw_iou_min=raw_scores[candidate],mask=volume,
                         stats=body_stats(world[volume],n)))
    volumes=np.stack([row['mask'] for row in plan])
    neighbors=score(volumes)
    featured=[0]
    while len(featured)<min(5,len(plan)):
        choices=[i for i in range(len(plan)) if i not in featured]
        featured.append(min(choices,key=lambda i:neighbors[i,featured].max()))
    out.mkdir(parents=True,exist_ok=True)
    audits=[]
    for new,variant in enumerate(featured,1):
        row=plan[variant]
        shape=world[row['mask']]
        replay=poses(shape,n,specs['moves'])
        stationary=np.stack([project(replay[i],n) for i in specs['checkpoints']])
        np.testing.assert_array_equal(stationary,shadows)
        multis,depth=depth_audit(shape,n)
        info=dict(specs,depth_states=depth,voxels=len(shape),components=row['stats']['components'])
        label=f'volume-{new}'
        np.savez_compressed(out/label,points=shape,targets=targets,shadows=stationary,depth_shadows=multis)
        (out/f'{label}.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        audits.append(dict(name=label,**{k:v for k,v in row.items() if k!='mask'}))
    report=dict(checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                rows=audits,guidance=guidance,seed=seed,raw_proposals=count,named_masks_match=True,
                all_depth_masks_match=preserve,selected_pairwise_iou=neighbors[np.ix_(featured,featured)].tolist(),
                selection=certificate)
    (out/'volume-series.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--samples',type=int,default=24)
    parser.add_argument('--preserve-depth',action='store_true')
    parser.add_argument('--guidance',type=float,default=.38)
    parser.add_argument('--seed',type=int,default=99217)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    a=parser.parse_args()
    series(a.checkpoint,a.model,a.out,a.samples,a.preserve_depth,a.guidance,a.seed,torch.device(a.device))
