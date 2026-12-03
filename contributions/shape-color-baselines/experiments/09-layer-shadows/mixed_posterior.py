"""Measure how fixed-light guidance changes 3D samples before the geometric repair."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from check_volumes import compatible, diagnostics, from_grid, light_rays, load, record_file, repair
from train_mixed_volumes import remap, synthesize


def evaluate(checkpoint,files,out,count,seed,device,weights):
    net,n=load(checkpoint,device)
    out.mkdir(parents=True,exist_ok=True)
    results=[]
    for file in files:
        info=json.loads(file.with_suffix('.json').read_bytes())
        with np.load(file) as data:
            original=data['targets'].astype(np.float32)
        wall=torch.from_numpy(original)[None]
        resized=torch.nn.functional.interpolate(wall,size=(n,n),mode='bilinear',align_corners=True)[0]>=.5
        pattern=resized.float()[None].to(device).repeat(count,1,1,1)
        reference=resized.numpy()
        angle=info.get('fit_tilt',(.65,.55))
        slope=torch.tensor(np.tan(np.deg2rad(angle)),dtype=torch.float32,device=device)[None].repeat(count,1)
        forward,_=remap(n,info['moves'],info['checkpoints'])
        forward=torch.from_numpy(forward.astype(np.int64))[None].to(device).repeat(count,1,1)
        rays=light_rays(n,info['moves'],angle,info['checkpoints'])
        possible=compatible(rays,reference,0.)
        metadata=dict(info,n=n,fit_tilt=angle)
        # The archive directory and source name distinguish otherwise identical output names.
        name=f'{file.parent.name}-{file.stem}'
        scene=out/name
        scene.mkdir(exist_ok=True)
        conditions=[]
        for i,weight in enumerate(weights):
            generated=synthesize(net,pattern,forward,slope,seed,34,weight).cpu().numpy()
            volumes=[from_grid(part) for part in generated]
            reports=[diagnostics(part>=.5,rays,reference,None,n)[0] for part in volumes]
            winner=max(range(len(volumes)),key=lambda j:(reports[j]['wall_min'],np.mean(reports[j]['wall'])))
            choice=volumes[winner]
            repair_volume=repair(rays,reference,possible,choice,.45,n)
            visible,_=diagnostics(repair_volume,rays,reference,None,n)
            if (choice>=.5).any():
                clipped=np.clip(choice,1e-5,1-1e-5)
                field=np.log(clipped/(1-clipped))/9.
                record_file(scene,'sample',f'guide-{i}',choice>=.5,rays,reference,metadata,n,field)
            if repair_volume.any():
                record_file(scene,'repair',f'guide-{i}',repair_volume,rays,reference,metadata,n)
            summary=dict(weight=weight,seed=seed,winner=winner,raw=reports[winner],repaired=visible,
                         raw_average_min=float(np.mean([row['wall_min'] for row in reports])),seed_cases=reports)
            conditions.append(summary)
            print(name,weight,'average raw',summary['raw_average_min'],
                  'best raw and repaired',reports[winner]['wall_min'],visible['wall_min'],flush=True)
        results.append(dict(name=name,path=str(file),one_fixed_light=angle,measures=conditions))
        payload=dict(checkpoint=str(checkpoint),checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                     seed=seed,samples_per_condition=count,studies=results)
        (out/'mixed-guidance.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('models',nargs='+',type=Path)
    parser.add_argument('--samples',type=int,default=10)
    parser.add_argument('--seed',type=int,default=29831)
    parser.add_argument('--weights',type=float,nargs='+',default=(0.,.16,.38,.71))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args()
    evaluate(args.checkpoint,args.models,args.out,args.samples,args.seed,torch.device(args.device),args.weights)
