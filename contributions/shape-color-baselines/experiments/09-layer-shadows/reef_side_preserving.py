"""Try fewer cross-axis moves to retain more volume on the cube's outside faces."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image

from connected_cover import run as cover
from readable_reef import align_targets,masks
from reef_ridges import trial
from search import fit_exact,lattice,metrics,pixel_ids,poses


def route_list():
    depth=list(product((1,),(-1,0,1),(-1,1)))
    across=list(product((0,2),(-1,1),(-1,1)))
    for a,b,pivot in product(depth,depth,across):
        if (a[1]==b[1]) and (a[2]!=b[2]):
            continue
        for steps in ((a,b,pivot),(a,pivot,b),(pivot,a,b)):
            yield steps


def pick(targets):
    n=27
    base=lattice(n)
    reduced=np.stack([np.asarray(Image.fromarray(t).convert('L').resize((n,n),Image.Resampling.LANCZOS))>=128
                      for t in targets])
    results=[]
    for route in route_list():
        positions=poses(base,n,route)
        indices=np.stack([pixel_ids(p,n) for p in positions])
        for middle in (1,2):
            _,cast,_=fit_exact(indices[[0,middle,3]],reduced,n)
            scores=metrics(cast,reduced)
            spatial=.65*scores.min()+.35*scores.mean()
            results.append((float(spatial),route,middle))
    results.sort(reverse=True)
    drawn=[]
    for score,route,middle in results:
        if any(mid==middle and len({tuple(t) for t in earlier}&{tuple(t) for t in route})==3
               for _,earlier,mid in drawn):
            continue
        drawn.append((score,route,middle))
        if len(drawn)==4:
            return drawn
    return drawn


def run(model,camera,out):
    archive=json.loads(model.with_suffix('.json').read_bytes())
    with np.load(model) as saved:
        points=saved['points']
    targets=masks(69)
    choices=pick(targets)
    out.mkdir(exist_ok=True,parents=True)
    selected=[]
    for idx,(score,route,middle) in enumerate(choices):
        branch=out/f'route-{idx}'
        branch.mkdir(exist_ok=True)
        source=branch/'input.npz'
        info=dict(archive,moves=route,checkpoints=[0,middle,3],porous_opening=dict(opening_route=[]))
        np.savez_compressed(source,points=points,targets=targets)
        source.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        print('Route',idx,score,route,middle,flush=True)
        align_targets(source,branch,23)
        cover_meta=json.loads((branch/'cover-0.json').read_bytes())['readable_alignment']
        selected.append((float(min(cover_meta['relaxed_iou'])),idx))
    selected.sort(reverse=True)
    for _,idx in selected[:2]:
        branch=out/f'route-{idx}'
        cover(branch/'cover-0.npz',branch/'connected',False,20)
        trial(branch/'connected/branched-1.npz',camera,branch/'body',True)
    (out/'ranked.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('model','camera','out'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    run(args.model,args.camera,args.out)

