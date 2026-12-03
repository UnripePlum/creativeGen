"""Separate empty slabs from visually hidden turns under a colored light model."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from search import depth_audit, lattice, layer_mask, metrics, move, pixel_ids, poses, project


BASE = 2.2*np.array([[8.8,2.1,1.2],[1.2,4.4,9.6],[5.1,6.2,2.2]])


def fill_missing(snapshot,n,info,expected):
    positions = lattice(n)
    edges = poses(positions,n,info['moves'])
    rays = np.stack([pixel_ids(edges[i],n) for i in info['checkpoints']])
    dark = np.stack([ndimage.distance_transform_edt(~image) for image in expected])
    penalty = np.take_along_axis(dark.reshape(len(dark),-1),rays,axis=1)
    holes = np.stack([ndimage.binary_fill_holes(q)&~q for q in expected])
    blocked = np.take_along_axis(holes.reshape(len(holes),-1),rays,axis=1)
    slab = n//3
    by_group = (positions+n//2)//slab
    occupied = {tuple(cell) for cell in (snapshot+n//2)//slab}
    offsets = np.array([[0,0,0],[0,0,1],[0,1,0],[0,-1,0],[1,0,-1],[-1,1,0]])
    missing = []
    fixed = []
    for cell in product(range(3),repeat=3):
        if cell in occupied:
            continue
        local = np.all(by_group==cell,axis=1)
        half = (np.asarray(cell)-1)*slab
        within = np.abs(positions-half).max(axis=1)<slab//2-1
        reach = np.flatnonzero(local&within)
        index = np.stack([np.ravel_multi_index((positions[reach]+step+n//2).T,(n,)*3) for step in offsets])
        penalty_map = penalty[:,index].sum(axis=(0,1))
        occluded_hole = blocked[:,index].any(axis=(0,1))
        footprint = (np.abs(positions[reach]-half)**2).sum(axis=1)
        goal = penalty_map+10000*occluded_hole+.007*footprint
        choice = int(np.argmin(goal))
        if occluded_hole[choice]:
            raise RuntimeError('No position preserves the other shapes\' enclosed openings')
        added = positions[index[:,choice]]
        fixed.append(added)
        missing.append(dict(slot=cell,anchor=positions[reach[choice]].tolist(),count=len(added)))
    return np.concatenate((snapshot,*fixed)),missing


def spectrum(points,n,shades):
    rays = pixel_ids(points,n)
    total = np.stack([np.bincount(rays,w,minlength=n*n) for w in shades.T],axis=1)/(n*2.2)
    return np.clip(np.rint(202*np.exp(-total)+31),0,255).astype(np.int16)


def run(model,out,walks,turns,seed):
    recipe = json.loads(model.with_suffix('.json').read_bytes())
    n = recipe['n']
    with np.load(model) as source:
        baseline,targets,anchors = source['points'],source['targets'],source['shadows']
    modified,fill = fill_missing(baseline,n,recipe,anchors)
    key = (modified+n//2)//(n//3)
    length = len(baseline)
    rng = np.random.default_rng(seed)
    colors = rng.normal(0,.11,(27,3))
    index = np.ravel_multi_index(key.T,(3,3,3))
    per_layer = BASE[key[:,1]]
    slot_colors = BASE[np.indices((3,3,3)).reshape(3,-1)[1]]*np.exp(colors)
    per_slot = slot_colors[index]
    scenes = ((length,per_layer[:length]),(length,per_slot[:length]),(len(modified),per_slot))
    actions = tuple(product(range(3),(-1,0,1),(-1,1)))
    size = walks*turns
    changes = np.zeros((3,size),dtype=np.int32)
    empty = np.zeros((2,size),dtype=bool)
    phase = 0
    hidden = []
    for walk in range(walks):
        pose = modified
        colors_before = [spectrum(pose[:count],n,tint) for count,tint in scenes]
        trace = []
        last = -1
        for step in range(turns):
            index = int(rng.integers(17 if last>=0 else 18))
            if last>=0:
                index += index>=(last^1)
            turn = actions[index]
            active = layer_mask(pose,n,*turn[:2])
            empty[0,phase],empty[1,phase] = not active[:length].any(),not active.any()
            trace.append(turn)
            pose = move(pose,n,turn)
            after = [spectrum(pose[:count],n,tint) for count,tint in scenes]
            for j,(a,b) in enumerate(zip(colors_before,after)):
                delta = np.max(np.abs(a-b),axis=1)
                changes[j,phase] = int(np.count_nonzero(delta>=8))
            if len(hidden)<512 and np.any(changes[:,phase]==0):
                hidden.append(dict(walk=walk+1,turn=step+1,actions=trace.copy(),changed=changes[:,phase].tolist()))
            colors_before = after
            last = index
            phase += 1
        if (walk+1)%250==0:
            print('sampled',phase,'visibly changed',np.count_nonzero(changes[:,:phase],axis=1).tolist(),flush=True)
    states = poses(modified,n,recipe['moves'])
    best = np.stack([project(states[i],n) for i in recipe['checkpoints']])
    depth,coverage = depth_audit(modified,n)
    models = [dict(slots='original three depth tints',active_slabs='original'),
              dict(slots='different pigments by slot',active_slabs='original'),
              dict(slots='different pigments by slot',active_slabs='all slots contain material')]
    for j,entry in enumerate(models):
        entry.update(no_pixels_changed=int(np.sum(changes[j]==0)),median_changed=float(np.median(changes[j])),
                     first_percentile_changed=float(np.quantile(changes[j],.01)))
    out.mkdir(parents=True,exist_ok=True)
    report = dict(walks=walks,turns=turns,seed=seed,legal_moves_tested=size,delta_threshold=8,
                  baseline_empty=int(empty[0].sum()),new_empty=int(empty[1].sum()),
                  models=models,coarse_optical_model='Additive per-voxel absorption then RGB quantization',
                  filled_slots=fill,examples=hidden,geometry_anchor_iou=metrics(best,targets).tolist(),depth=coverage)
    meta = dict(recipe,iou=metrics(best,targets).tolist(),depth_states=coverage)
    np.savez_compressed(out/'full-slots.npz',points=modified,targets=targets,shadows=best,depth_shadows=depth)
    (out/'full-slots.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    pigments = [dict(slot=((np.array(cell)-1)*(n//3)).tolist(),optical_absorption=slot_colors[i].tolist())
                for i,cell in enumerate(product(range(3),repeat=3))]
    (out/'colored-slots.json').write_text(json.dumps(dict(materials=pigments),indent=2),encoding='utf-8')
    (out/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('examples','filled_slots')}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--walks',type=int,default=1400)
    parser.add_argument('--turns',type=int,default=96)
    parser.add_argument('--seed',type=int,default=99588)
    args = parser.parse_args()
    run(args.model,args.out,args.walks,args.turns,args.seed)
