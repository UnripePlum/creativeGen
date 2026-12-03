"""Independent paired validation of mixed-axis volume diffusion and exact ray repair."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from check_volumes import (center_weight, compatible, diagnostics, expose, from_grid, light_rays, load, record_file,
                           repair, summarize)
from search import metrics
from train_mixed_volumes import LEGAL, corpus, remap, synthesize
from train_volumes import sculptures


def hollow_forms(size,seed,count):
    """Separate analytic body generator with hollow shells, ribs, and oblique cuts."""
    random=np.random.default_rng(seed)
    grid=np.linspace(-1.,1.,size)
    yy,zz,xx=np.meshgrid(grid,grid,grid,indexing='ij',sparse=True)
    fields=[]
    for _ in range(count):
        body=np.zeros((size,)*3,dtype=bool)
        for slab in (-1,0,1):
            angle=random.uniform(-np.pi,np.pi)
            center=random.uniform(-.32,.32,2)
            x=(xx-center[0])*np.cos(angle)-(zz-center[1])*np.sin(angle)
            z=(xx-center[0])*np.sin(angle)+(zz-center[1])*np.cos(angle)
            y=yy-slab*.67-(x*.22+z*.17)*random.uniform(-1,1)
            radii=random.uniform((.33,.19,.12),(.73,.52,.25))
            shape=(x/radii[0])**2+(z/radii[1])**2+(y/radii[2])**2
            band=(shape<1.)&(shape>random.uniform(.24,.56))&(z-.28*x>random.uniform(-.3,.02))
            rib=((z-.42*x+.12)**2+(y+.06)**2<random.uniform(.085,.16)**2)&(abs(x)<radii[0])
            body|=(band|rib)&(abs(yy-slab*.67)<.32)
        fields.append(body)
    return np.stack(fields)


def alternate_paths(size,seed,count):
    random=np.random.default_rng(seed)
    cases=[]
    for _ in range(count):
        first = [move for move in LEGAL if move[0]!=1]
        route=[first[int(random.integers(len(first)))]]
        for _ in range(int(random.integers(6,11))):
            next_turns=[move for move in LEGAL if move[:2]!=route[-1][:2]]
            route.append(next_turns[int(random.integers(len(next_turns)))])
        anchors=(0,int(random.integers(2,len(route))),len(route))
        cases.append((route,anchors,remap(size,route,anchors)[0]))
    return cases


def across_samples(net,symbols,forward,slopes,count,seed,device):
    condition=torch.from_numpy(symbols.astype(np.float32))[None].to(device).repeat(count,1,1,1)
    movement=torch.from_numpy(forward.astype(np.int64))[None].to(device).repeat(count,1,1)
    light=torch.tensor(slopes,dtype=torch.float32,device=device)[None].repeat(count,1)
    volumes=synthesize(net,condition,movement,light,seed,28).cpu().numpy()
    return np.stack([from_grid(part) for part in volumes])


def matched_control(rays,symbols,allowed,keep,n,mass):
    exact=repair(rays,symbols,allowed,keep,.93,n)
    if exact.sum()<mass:
        available=np.flatnonzero(allowed&~exact)
        ordered=np.argsort(-keep[available],kind='stable')
        exact[available[ordered[:mass-int(exact.sum())]]]=True
    return exact


def connected_control(rays,symbols,allowed,keep,n,mass):
    """Prefer the interior and grow from adjacent material before spending spare mass."""
    step=np.zeros((3,3,3),dtype=np.uint8)
    step[1,1,[0,2]]=step[1,[0,2],1]=step[[0,2],1,1]=1
    ordered=np.flatnonzero(allowed)
    ordered=ordered[np.argsort(-keep[ordered],kind='stable')]
    initial=None
    for fraction in (.75,.55,.35,0.):
        kernel=np.zeros(len(allowed),dtype=float)
        kernel[ordered[:round(mass*fraction)]]=.67
        chosen=repair(rays,symbols,allowed,.53*keep+kernel,.57,n)
        if chosen.sum()<=mass:
            initial=chosen
            break
    if initial is None:
        return chosen

    shape=initial.reshape((n,)*3)
    slabs=tuple(np.split(shape,3,axis=1))
    for _ in range(20):
        remain=mass-int(shape.sum())
        if not remain:
            break
        degree=np.concatenate([ndimage.convolve(slab.astype(np.uint8),step,mode='constant')
                               for slab in slabs],axis=1).ravel()
        available=np.flatnonzero(allowed&~initial)
        value=keep[available]+.22*np.minimum(degree[available],4)+.9*(degree[available]>0)
        keep_more=np.argsort(-value,kind='stable')[:min(remain,max(24,mass//12))]
        initial[available[keep_more]]=True
    return initial


def paired(rows,field,first,second):
    delta=np.array([row['methods'][first][field]-row['methods'][second][field] for row in rows])
    random=np.random.default_rng(86571)
    interval=np.quantile(random.choice(delta,(5000,len(delta)),replace=True).mean(axis=1),(.025,.975))
    return dict(mean=float(delta.mean()),interval=interval.tolist(),increased=int((delta>1e-8).sum()),
                unchanged=int((np.abs(delta)<=1e-8).sum()),decreased=int((delta< -1e-8).sum()))


def evaluate(paths,out,count,samples,seed,device):
    loaded={name:load(path,device) for name,path in paths.items()}
    grids={size for _,size in loaded.values()}
    if len(grids)!=1:
        raise ValueError('The checkpoints must use the same lattice resolution.')
    n=grids.pop()
    out.mkdir(parents=True,exist_ok=True)
    receipts={name:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
              for name,path in paths.items()}
    random = torch.Generator(device='cpu').manual_seed(seed+1957)
    standard,_,slopes=sculptures(count,n,torch.device('cpu'),random,spread=.72)
    standard_paths=[(route,anchors,forward) for route,anchors,forward,_ in corpus(n,seed+872,count,9)]
    alternate=hollow_forms(n,seed+3921,count)
    alternate_paths_list=alternate_paths(n,seed+51851,count)
    alt_slopes=np.random.default_rng(seed+43713).uniform(-.36,.36,(count,2))
    scenarios=(('same-family',standard.numpy(),slopes.numpy(),standard_paths),
               ('hollow-shells',alternate,alt_slopes,alternate_paths_list))
    reports={}
    for label,solids,lights,recipes in scenarios:
        rows=[]
        for index,(body,slope,(route,anchors,forward)) in enumerate(zip(solids,lights,recipes)):
            aim=np.rad2deg(np.arctan(slope)).tolist()
            truth=from_grid(body).astype(bool)
            rays=light_rays(n,route,aim,anchors)
            observation=expose(rays,truth,(3,n,n))
            available=compatible(rays,observation,0.)
            keep=center_weight(available,n)
            selected={'Visual hull': available}
            sizes={}
            for name,(net,_) in loaded.items():
                values=across_samples(net,observation,forward,slope,samples,seed+index*89,device)
                wall_quality=[metrics(expose(rays,form>=.5,observation.shape),observation) for form in values]
                best=max(range(samples),key=lambda i:(wall_quality[i].min(),wall_quality[i].mean()))
                profile=ndimage.gaussian_filter(values[best].reshape((n,)*3),.52).ravel()
                generated=repair(rays,observation,available,profile,.45,n)
                control=matched_control(rays,observation,available,keep,n,int(generated.sum()))
                connected=connected_control(rays,observation,available,keep,n,int(generated.sum()))
                selected.update({f'{name} raw':values[best]>=.5,f'{name} repaired':generated,f'{name} geometry':control,
                                 f'{name} connected geometry':connected})
                sizes[name]=dict(generated=int(generated.sum()),geometric=int(control.sum()),
                                 connected_geometric=int(connected.sum()))
            details={name:diagnostics(group,rays,observation,truth,n)[0] for name,group in selected.items()}
            for record in details.values():
                record['component_total']=sum(record['slab_components'])
            for name,group in selected.items():
                if not name.endswith(' raw'):
                    np.testing.assert_array_equal(expose(rays,group,observation.shape),observation)
            rows.append(dict(case=index,route=route,checkpoints=anchors,tilt=aim,methods=details,mass=sizes))
            if index in (0,1):
                meta=dict(n=n,moves=route,checkpoints=anchors,fit_tilt=aim,
                          subjects=('first','second','third'),labels=('first','second','third'))
                for method,group in {'Truth':truth,**selected}.items():
                    if group.any():
                        record_file(out,f'{label}-{index}',method,group,rays,observation,meta,n)
            if (index+1)%8==0 or index+1==count:
                print(label,index+1,'of',count,flush=True)
        comparisons={name:{baseline:{field:paired(rows,field,f'{name} repaired',f'{name} {baseline}')
                                     for field in ('wall_min','volume_iou','voxels','component_total')}
                           for baseline in ('geometry','connected geometry')} for name in paths}
        reports[label]=dict(summary=summarize(rows),paired=comparisons,rows=rows)
        report=dict(seed=seed,grid=n,cases_per_family=count,proposals_per_case=samples,
                    checkpoints=receipts,families=reports)
        (out/'mixed-validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({key:family['summary'] for key,family in reports.items()}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--checkpoints',nargs='+',type=Path,required=True)
    parser.add_argument('--cases',type=int,default=48)
    parser.add_argument('--samples',type=int,default=5)
    parser.add_argument('--seed',type=int,default=80237)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    settings=parser.parse_args()
    evaluate({path.parent.name:path for path in settings.checkpoints},settings.out,settings.cases,settings.samples,
             settings.seed,torch.device(settings.device))
