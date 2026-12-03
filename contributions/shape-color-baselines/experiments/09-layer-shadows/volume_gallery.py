"""Show how several distinct 3D samples can satisfy the same three shadow constraints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from check_volumes import compatible, diagnostics, expose, from_grid, light_rays, load, record_file, repair
from posterior_volumes import diffuse
from search import metrics


def iou(a,b):
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))


def gallery(checkpoint, model, out, count, seed, device):
    out.mkdir(parents=True,exist_ok=True)
    net,n = load(checkpoint,device)
    info = json.loads(model.with_suffix('.json').read_bytes())
    if [m[:2] for m in info['moves']]!=[[1,-1],[1,1]]:
        raise ValueError('Use a model with a front turn and a rear turn.')
    with np.load(model) as archive:
        aim = torch.from_numpy(archive['targets'].astype(np.float32))[None]
    desired = (torch.nn.functional.interpolate(aim,size=(n,n),mode='bilinear',align_corners=True)[0]>=.5).numpy()
    tilt = info.get('fit_tilt',(0.,0.))
    rays = light_rays(n,info['moves'],tilt)
    available = compatible(rays,desired,0.)
    achievable = expose(rays,available,desired.shape)
    assert not (achievable&~desired).any()
    signs = torch.tensor([row[2] for row in info['moves']],device=device)[None]
    illumination = torch.as_tensor(np.tan(np.deg2rad(tilt)),dtype=torch.float32,device=device)[None]
    condition = torch.from_numpy(desired.astype(np.float32))[None].to(device)
    groups = []
    for i in range(0,count,8):
        quantity = min(8,count-i)
        b = diffuse(net,condition.repeat(quantity,1,1,1),signs.repeat(quantity,1),
                    illumination.repeat(quantity,1),seed+i*117,.41,30)
        for j,raw in enumerate(b):
            density = from_grid(raw)
            repaired = repair(rays,achievable,available,density,.44,n)
            checks,seen = diagnostics(repaired,rays,achievable,None,n)
            np.testing.assert_array_equal(seen,achievable)
            groups.append(dict(index=i+j,batch_seed=seed+i*117,noise_position=j,points=repaired,
                               parts=sum(checks['slab_components']),volume=int(repaired.sum())))
    similar_to_first = lambda row: row['parts'] + .001*abs(row['volume']-np.median([r['volume'] for r in groups]))
    survivors = [min(groups,key=similar_to_first)]
    remaining = [row for row in groups if row['index']!=survivors[0]['index']]
    while len(survivors)<min(5,count):
        def rank(row):
            distinct = min(1-iou(row['points'],previous['points']) for previous in survivors)
            return distinct-.003*row['parts']

        chosen = max(remaining,key=rank)
        survivors.append(chosen)
        remaining = [row for row in remaining if row['index']!=chosen['index']]
    distances = [[iou(a['points'],b['points']) for b in survivors] for a in survivors]
    rows=[]
    for i,variant in enumerate(survivors):
        # Retain the same SDXL references for actual wall evaluation.
        settings = dict(info,n=n,checkpoints=[0,1,2],fit_tilt=tilt)
        record_file(out,f'form-{i+1}','learned',variant['points'],rays,desired,settings,n)
        rows.append({key:value for key,value in variant.items() if key!='points'})
    result = dict(seed=seed,draws=count,selected=rows,exact_common_reachable_wall_masks=True,
                  common_wall_target_iou=metrics(achievable,desired).tolist(),volume_pairwise_iou=distances)
    (out/'forms.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('subject',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--seed',type=int,default=17883)
    p.add_argument('--count',type=int,default=32)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    a=p.parse_args()
    gallery(a.checkpoint,a.subject,a.out,a.count,a.seed,a.device)
