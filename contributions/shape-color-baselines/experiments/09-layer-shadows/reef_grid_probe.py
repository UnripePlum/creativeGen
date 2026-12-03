"""Compare 3- and 4-layer routes at the same coarse spatial resolution."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image

from readable_reef import masks
from search import fit_exact,metrics
from sequence_search import shifted


N=24


def turn(body,side,action):
    axis,layer,sign=action
    use=body[:,axis]//(N//side)==layer
    result=body.copy()
    a,b=(axis+1)%3,(axis+2)%3
    if sign==1:
        result[use,a]=N-1-body[use,b]
        result[use,b]=body[use,a]
    else:
        result[use,a]=body[use,b]
        result[use,b]=N-1-body[use,a]
    return result


def stencil(grid):
    return (N-1-grid[:,2])*N+grid[:,0]


def candidates(body,side,samples):
    arms=list(product(range(3),range(side),(-1,1)))
    initial=stencil(body)
    first={a:turn(body,side,a) for a in arms}
    first_maps={a:stencil(p) for a,p in first.items()}
    rng=np.random.default_rng(7023)
    for a,b in product(arms,repeat=2):
        if a[:2]==b[:2] and a[2]!=b[2]:
            continue
        yield (a,b),1,np.stack((initial,first_maps[a],stencil(turn(first[a],side,b))))
    chosen=set()
    for _ in range(samples):
        a,b,c=(arms[k] for k in rng.integers(len(arms),size=3))
        if ((a,b,c) in chosen or len({a[0],b[0],c[0]})<2 or
                (a[:2]==b[:2] and a[2]!=b[2]) or (b[:2]==c[:2] and b[2]!=c[2])):
            continue
        chosen.add((a,b,c))
        next_pose=turn(first[a],side,b)
        ending=stencil(turn(next_pose,side,c))
        for boundary,mid in ((1,first_maps[a]),(2,stencil(next_pose))):
            yield (a,b,c),boundary,np.stack((initial,mid,ending))


def compare(out,samples):
    base=masks(69)
    reference=np.stack([np.asarray(Image.fromarray(t).convert('L').resize((N,N),Image.Resampling.LANCZOS))>=128
                        for t in base])
    grid=np.indices((N,)*3,dtype=np.int16).reshape(3,-1).T
    out.mkdir(exist_ok=True,parents=True)
    results={}
    for side in (3,4):
        # Screen routes with the identical masks. Then adjust the best candidates by two coarse pixels.
        front=[]
        for route,middle,rays in candidates(grid,side,samples):
            _,projected,_=fit_exact(rays,reference,N)
            stats=metrics(projected,reference)
            merit=float(.74*stats.min()+.26*stats.mean())
            front.append((merit,route,middle,stats,rays))
            front.sort(key=lambda row:row[0],reverse=True)
            del front[14:]
        report=[]
        for merit,route,middle,base_fit,rays in front:
            here=reference.copy()
            found=merit
            edits=[(0,0)]*3
            for nearby in (2,1):
                for i in range(3):
                    x,y=edits[i]
                    for dx,dy in product((-nearby,0,nearby),repeat=2):
                        proposed=shifted(reference[i],y+dy,x+dx)
                        if proposed.sum()!=reference[i].sum():
                            continue
                        next_targets=here.copy()
                        next_targets[i]=proposed
                        _,image,_=fit_exact(rays,next_targets,N)
                        values=metrics(image,next_targets)
                        priority=.74*values.min()+.26*values.mean()
                        if priority>found:
                            found=float(priority)
                            here=next_targets
                            edits[i]=(x+dx,y+dy)
            allowed,result,_=fit_exact(rays,here,N)
            packed=grid[allowed]
            # Base geometrical span and supported occupied slots, before connected reconstruction.
            report.append(dict(fit=metrics(result,here).tolist(),route=route,middle=middle,
                               score=found,span=np.ptp(packed,axis=0).tolist(),support_voxels=len(packed),
                               slots=len(np.unique(packed//(N//side),axis=0)),
                               base_fit=base_fit.tolist(),offsets=edits))
        report.sort(key=lambda item:item['score'],reverse=True)
        results[str(side)]=report
        print(side,report[0],flush=True)
    (out/'grid-probe.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--samples',type=int,default=1400)
    a=cli.parse_args()
    compare(a.out,a.samples)

