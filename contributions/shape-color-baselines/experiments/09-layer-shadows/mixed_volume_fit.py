"""Compare neural and geometric volume selection under the same artwork shadow constraints."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from check_volumes import load
from connected_cover import choose_components, ray_system, trim_components
from organic_hull import body_stats
from search import depth_audit, lattice, metrics, poses, project
from train_mixed_volumes import lighting_grid, projections, remap, synthesize


def draw_proposals(net,grid,images,info,tilt,seed,samples,device,guidance=0.):
    normalized = torch.from_numpy(images.astype(np.float32))[None]
    aim = torch.nn.functional.interpolate(normalized,size=(grid,grid),mode='bilinear',align_corners=True)
    aim = (aim>=.50).float().to(device).repeat(samples,1,1,1)
    forward,inverse = [torch.from_numpy(a.astype(np.int64)).to(device)[None].repeat(samples,1,1)
                       for a in remap(grid,info['moves'],info['checkpoints'])]
    light = torch.tensor(np.tan(np.deg2rad(tilt)),device=device,dtype=torch.float32)[None].repeat(samples,1)
    draws = synthesize(net,aim,forward,light,seed,30,guidance)
    compared = projections((draws>=.5).float(),inverse,lighting_grid(grid,light))>=.5
    nominal = ((compared&aim.bool()).sum((-2,-1))/(compared|aim.bool()).sum((-2,-1)).clamp_min(1))
    scores = nominal.min(1).values
    return draws,scores


def proposed(net,grid,images,info,tilt,seed,samples,device,guidance=0.):
    draws,scores=draw_proposals(net,grid,images,info,tilt,seed,samples,device,guidance)
    picks = torch.topk(scores,min(3,samples)).indices
    return draws[picks],scores.cpu().tolist()


def to_world(samples,n):
    converted = torch.nn.functional.interpolate(samples[:,None],size=(n,n,n),mode='trilinear',align_corners=True)[:,0]
    camera = converted.max(dim=0).values.cpu().numpy()
    return camera[:,::-1,:].transpose(2,0,1).ravel()


def fit(checkpoint,model,out,tilt,seed,samples,preserve,device,guidance=0.):
    info = json.loads(model.with_suffix('.json').read_bytes())
    n = info['n']
    with np.load(model) as values:
        initial,targets,reference = [values[key] for key in ('points','targets','shadows')]
    net,g = load(checkpoint,device)
    image_support,neural_scores = proposed(net,g,reference,info,tilt,seed,samples,device,guidance)
    neural = to_world(image_support,n)
    points = lattice(n)
    original = np.ravel_multi_index((initial+n//2).T,(n,)*3)
    initial_map = np.zeros(len(points),dtype=bool)
    initial_map[original] = True
    smoothed = ndimage.gaussian_filter(initial_map.reshape(n,n,n).astype(float),1.45).ravel()
    maps,required,allowed = ray_system(points,initial,reference,info,preserve)
    groups,cert = choose_components(points,maps,required,allowed,n,35)
    variants = [('geometry',None,0.),('local',smoothed,3.5),('diffusion',neural,3.5),('diffusion-strong',neural,7.0)]
    historical,_ = depth_audit(initial,n)
    reports = []
    bodies=[]
    out.mkdir(parents=True,exist_ok=True)
    for name,field,weight in variants:
        kept = trim_components(groups,points,maps,required,original,n,2,field,weight)
        visible = np.zeros_like(required)
        visible[maps[kept]] = True
        np.testing.assert_array_equal(visible,required)
        output = points[kept]
        stages = poses(output,n,info['moves'])
        shadows = np.stack([project(stages[i],n) for i in info['checkpoints']])
        np.testing.assert_array_equal(shadows,reference)
        deep,summary = depth_audit(output,n)
        if preserve:
            np.testing.assert_array_equal(deep,historical)
        flag=np.zeros_like(initial_map)
        flag[kept]=True
        bodies.append(flag)
        stat=dict(name=name,weight=weight,body=body_stats(output,n),depth=summary,
                  matching_original_volume=float((flag&initial_map).sum()/((flag|initial_map).sum())),
                  projection_vs_original=metrics(shadows,reference).tolist(),
                  prior_mean_on_voxels=float(neural[kept].mean()))
        reports.append(stat)
        description=dict(info,mixed_diffusion=stat,depth_states=summary)
        np.savez_compressed(out/f'{name}.npz',points=output,targets=targets,shadows=shadows,depth_shadows=deep)
        (out/f'{name}.json').write_text(json.dumps(description,indent=2),encoding='utf-8')
    spread = [[float((a&b).sum()/((a|b).sum())) for b in bodies] for a in bodies]
    report = dict(used_checkpoint=str(checkpoint),optical_constraints_identical=True,exact_64=preserve,
                  proposals=samples,guidance=guidance,generated_ray_minima=neural_scores,connected_cover=cert,
                  forms=reports,geometry_similarity=spread)
    (out/'volume-control.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--tilt',nargs=2,type=float,default=(.65,.55))
    p.add_argument('--seed',type=int,default=20281)
    p.add_argument('--samples',type=int,default=9)
    p.add_argument('--guidance',type=float,default=0.)
    p.add_argument('--preserve-depth',action='store_true')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    a=p.parse_args()
    fit(a.checkpoint,a.model,a.out,a.tilt,a.seed,a.samples,a.preserve_depth,a.device,a.guidance)
