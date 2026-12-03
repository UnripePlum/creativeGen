"""Select generated shadow targets with room for a hidden, common-axis support."""

import argparse
import heapq
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from connect_relief import bridge
from depth_search import find_layers, relief_geometry
from detail_orbits import quality
from search import OUT, contact_sheet, depth_audit, metrics, poses, project
from sequence_search import normalize, shifted, target_pools


def ring(size,radius):
    y,x = np.indices((size,size))-size//2
    distance = np.hypot(x,y)
    return (distance<=radius)&(distance>=1.7)


def rank(reference,observed):
    values = metrics(observed,reference)
    wrong = [
        max(metrics(single[None],other[None])[0] for j,other in enumerate(reference) if i!=j)
        for i,single in enumerate(observed)
    ]
    return float(values.min()+.23*values.mean()+.44*(values-wrong).min())


def prepare(subjects,seeds,size,arc):
    pools = target_pools(subjects,size,seeds,(OUT/'iris-subjects'/'raw',))
    options = []
    for group in pools:
        entries = []
        for path,fit,shape in group:
            step = max(2,size//19)
            maximum = 4*step
            for dy,dx in product(range(-maximum,maximum+1,step),repeat=2):
                moved = shifted(shape,dy,dx)
                if moved.sum()==shape.sum() and (moved&arc).sum()>=.97*arc.sum():
                    entries.append((path,fit,(dy,dx),moved))
        if not entries:
            raise RuntimeError('No image of a subject can hide the opening and hub.')
        options.append(entries)
    return options


def fit(masks,turns,hub,slack,width,keep):
    # Work in the material's home frame for every optical constraint.
    front,rear = turns
    angles = np.array(((0,0,0),(front,0,0),(front,0,rear)))
    references = np.stack([[np.rot90(mask,move) for mask,move in zip(masks,acts)]
                           for acts in angles.T])
    pieces = []
    for images in references:
        distances = np.stack([ndimage.distance_transform_edt(~mask) for mask in images])
        feasible = (distances.max(axis=0)<=slack)|hub
        labels,_ = ndimage.label(feasible)
        h = np.argwhere(hub)[0]
        section = labels==labels[tuple(h)]
        y,x = np.indices(section.shape)-len(section)//2
        allowed = section & (np.hypot(x,y)>=1.7)
        labels,_ = ndimage.label(allowed)
        allowed &= labels==labels[tuple(h)]
        exact = (distances.max(axis=0)==0)&allowed
        component,_ = ndimage.label(exact)
        sizes = np.bincount(component.ravel())
        exact &= sizes[component]>=keep
        if width:
            softened = ndimage.gaussian_filter(exact.astype(float),.65)
            exact |= (softened>=.34)&allowed
        shape = exact|hub
        path_cost = 1+3.7*(distances**1.5).sum(axis=0)
        path_cost[~allowed] = np.inf
        while True:
            labels,length = ndimage.label(shape)
            if length==1:
                break
            origin = labels==labels[tuple(h)]
            endpoints = shape&~origin
            selected = np.array(bridge(origin,endpoints,path_cost))
            rib = np.zeros_like(shape)
            rib[tuple(selected.T)] = True
            if width:
                rib |= ndimage.binary_dilation(rib)&allowed&(distances.max(axis=0)<=slack)
            shape |= rib
        assert ndimage.label(shape)[1]==1
        pieces.append(shape)
    material = np.stack(pieces)
    wall = np.stack([np.logical_or.reduce([np.rot90(layer,-move) for layer,move in zip(material,acts)])
                     for acts in angles])
    return material,wall


def optimize(out,subjects,seeds,draws,seed,grid,final):
    rng = np.random.default_rng(seed)
    coarse_hub = ring(grid,grid*.053)
    pools = prepare(subjects,seeds,grid,coarse_hub)
    print('placements', [len(group) for group in pools], flush=True)
    orientations = list(product((-1,1),repeat=2))
    recipes = {turn: np.array(((0,0,0),(turn[0],0,0),(turn[0],0,turn[1]))) for turn in orientations}
    leaders = []
    for sample in range(draws):
        path = tuple(int(rng.integers(len(group))) for group in pools)
        reference = np.stack([group[entry][3] for group,entry in zip(pools,path)])
        for j,(turn,angles) in enumerate(recipes.items()):
            _,forward = find_layers(reference,angles)
            bound = rank(reference,forward)
            item = (bound,sample,j,path)
            if len(leaders)<180:
                heapq.heappush(leaders,item)
            elif bound>leaders[0][0]:
                heapq.heapreplace(leaders,item)
        if (sample+1)%6000==0:
            print('placements checked',sample+1,'best',max(leaders)[0],flush=True)
    full_hub = ring(final,final*.054)
    quality_pool = []
    unique = set()
    for _,sample,j,path in sorted(leaders,reverse=True):
        key = (j,path)
        if key in unique:
            continue
        unique.add(key)
        items = [group[entry] for group,entry in zip(pools,path)]
        positions = [tuple(round(value*final/grid) for value in offset) for _,_,offset,_ in items]
        raw = [normalize(path,final,fit) for path,fit,_,_ in items]
        targets = np.stack([shifted(mask,*change) for mask,change in zip(raw,positions)])
        for slack,width,minimum in ((1.,0,4),(1.44,1,5),(2.,1,8)):
            solid,projected = fit(targets,orientations[j],full_hub,slack,width,minimum)
            value = rank(targets,projected)
            areas = solid.sum(axis=(1,2))
            marginal = (projected&~targets).sum(axis=(1,2))
            penalty = .12*max(0,(.13-areas.min()/areas.sum()))+.10*(marginal/np.maximum(1,targets.sum((1,2)))).mean()
            quality_pool.append((value-penalty,sample,j,slack,width,minimum,items,solid,targets,projected,positions))
    shortlist = sorted(quality_pool,key=lambda row:row[0],reverse=True)
    out.mkdir(parents=True,exist_ok=True)
    trials = []
    tested = set()
    for score,_,j,slack,width,minimum,items,material,targets,seen,offsets in shortlist:
        labels = [path.stem for path,*_ in items]
        if tuple(labels) in tested:
            continue
        tested.add(tuple(labels))
        front,rear = orientations[j]
        route = [(1,-1,front),(1,1,rear)]
        sculpture = relief_geometry(material,final)
        shadows = np.stack([project(state,final) for state in poses(sculpture,final,route)])
        np.testing.assert_array_equal(shadows,seen)
        depth,audit = depth_audit(sculpture,final)
        hidden = (targets&full_hub).sum(axis=(1,2))/full_hub.sum()
        data = dict(n=final,moves=route,checkpoints=[0,1,2],subjects=subjects,labels=labels,
                    source_paths=[str(path.relative_to(OUT)) for path,*_ in items],
                    fits=[item[1] for item in items],offsets=offsets,slack=slack,width=width,
                    minimum=minimum,support_coverage=hidden.tolist(),rank=score,
                    physical_parts=[1,1,1],depth_states=audit,**quality(seen,targets))
        stem = out/f'candidate-{len(trials)+1}'
        contact_sheet(targets,shadows,final,labels,stem.with_suffix('.png'),subjects)
        np.savez_compressed(stem,points=sculpture,targets=targets,shadows=shadows,
                            depth_shadows=depth,layer_masks=material)
        stem.with_suffix('.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
        print(json.dumps(data),flush=True)
        trials.append(data)
        if len(trials)>=5:
            break
    summary = dict(attempted=draws,turn_conditions=len(orientations),final_fits=len(quality_pool),
                   per_subject_placements=[len(part) for part in pools],candidates=trials)
    (out/'search.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--subjects',nargs=3,default=('bat','moon','octopus'))
    parser.add_argument('--seeds',nargs='*',type=int,default=[])
    parser.add_argument('--draws',type=int,default=24000)
    parser.add_argument('--seed',type=int,default=13109)
    parser.add_argument('--grid',type=int,default=39)
    parser.add_argument('--final',type=int,default=69)
    args = parser.parse_args()
    optimize(args.out,args.subjects,args.seeds,args.draws,args.seed,args.grid,args.final)
