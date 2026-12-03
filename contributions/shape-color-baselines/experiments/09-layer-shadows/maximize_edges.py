"""Strengthen the least visible depth turns while preserving the three staged shadows."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from balance_slabs import mesh_guard
from detail_orbits import list_layers
from organic_hull import body_stats
from search import depth_audit, lattice, pixel_ids, poses, project


def depth_route():
    states = list(product(range(4),repeat=3))
    edges = []
    for i,state in enumerate(states):
        for layer in range(3):
            route = list(state)
            route[layer]=(route[layer]+1)%4
            edges.append((i,states.index(tuple(route)),layer))
    return np.array(states),np.array(edges)


def distance_from_parts(flags,n):
    slot=n//3
    material=flags.reshape(n,n,n)
    spacing = np.full(material.shape,np.inf)
    for start in product(range(0,n,slot),repeat=3):
        region = tuple(slice(k,k+slot) for k in start)
        if material[region].any():
            spacing[region] = ndimage.distance_transform_edt(~material[region])
    return spacing.ravel()


def greedy(model,out,limit,original=None,fragment=None):
    metadata = json.loads(model.with_suffix('.json').read_bytes())
    n=metadata['n']
    with np.load(model) as saved:
        initial,goals,baseline,expected = (saved[key] for key in ('points','targets','shadows','depth_shadows'))
    body = lattice(n)
    coordinates = np.ravel_multi_index((initial+n//2).T,(n,)*3)
    active = np.zeros(len(body),dtype=bool)
    active[coordinates] = True
    planes = list_layers(initial,n).reshape(3,-1)
    slab = (body[:,1]+n//2)//(n//3)
    pixels = pixel_ids(body,n)
    tour = poses(body,n,metadata['moves'])
    checkpoint_rays = np.stack([pixel_ids(tour[i],n) for i in metadata['checkpoints']])
    legal = np.take_along_axis(baseline.reshape(len(baseline),-1),checkpoint_rays,axis=1).all(axis=0)
    if original:
        from refine_parts import label_parts
        with np.load(original) as source:
            piece = label_parts(source['points'],n)[fragment-1][0]
        acquired = np.zeros((n,n,n),dtype=bool)
        acquired[tuple((piece+n//2).T)] = True
        legal &= ndimage.distance_transform_edt(~acquired).ravel()>1.4
    states, edges = depth_route()
    left,right,axis = edges.T
    mapper = np.stack([np.argsort(np.rot90(np.arange(n*n).reshape(n,n),-spin).ravel()) for spin in range(4)])
    walls = expected.reshape(64,-1).copy()
    closest = (walls[left]^walls[right]).sum(axis=1)
    initial_changes = closest.copy()
    after = []
    for step in range(limit):
        proximity = distance_from_parts(active,n)
        eligible = np.flatnonzero(legal&~active&~planes[slab,pixels]&(proximity<=1.44))
        if not len(eligible):
            break
        first = np.lexsort((proximity[eligible],pixels[eligible],slab[eligible]))
        eligible = eligible[first]
        unique = np.r_[True,np.diff((slab[eligible]*n*n+pixels[eligible]))!=0]
        eligible = eligible[unique]
        groups = slab[eligible]
        physical = mapper[states[:,groups].T,pixels[eligible,None]]
        rows = np.arange(len(states))[None,:]
        additions = ~walls[rows,physical]
        left_ids,right_ids = physical[:,left],physical[:,right]
        hits_left,hits_right = additions[:,left],additions[:,right]
        same = left_ids==right_ids
        weight_a = np.where(walls[right[None],left_ids],-1,1)*hits_left
        weight_b = np.where(walls[left[None],right_ids],-1,1)*hits_right
        delta = np.where(same & hits_left & hits_right,0,weight_a+weight_b)
        result = closest+delta
        p = np.partition(result,10,axis=1)[:,:11]
        previous=np.partition(closest,10)[:11]
        improve = (p.min(axis=1)-previous.min())*6. + (p.mean(axis=1)-previous.mean())
        improve += (result.mean(axis=1)-closest.mean())*.035
        improve -= .029*(proximity[eligible]-1)
        choice = int(np.argmax(improve))
        if improve[choice]<=.006:
            break
        pick = eligible[choice]
        active[pick] = True
        walls[np.arange(len(states)),physical[choice]] = True
        np.testing.assert_array_equal(result[choice],(walls[left]^walls[right]).sum(axis=1))
        closest = result[choice]
        if step%15==0 or step==limit-1:
            after.append(dict(additions=step+1,minimum=int(closest.min()),smallest_ten_mean=float(np.sort(closest)[:10].mean())))
        planes[slab[pick],pixels[pick]] = True
    created = body[active]
    moved = poses(created,n,metadata['moves'])
    shadows=np.stack([project(moved[i],n) for i in metadata['checkpoints']])
    np.testing.assert_array_equal(baseline,shadows)
    verification,depth = depth_audit(created,n)
    np.testing.assert_array_equal(walls.reshape(verification.shape),verification)
    outcome = dict(added_voxels=len(created)-len(initial),original_voxels=len(initial),
                   minimum_by_layer_before=[int(initial_changes[axis==i].min()) for i in range(3)],
                   minimum_by_layer_after=[int(closest[axis==i].min()) for i in range(3)],
                   exact_named_masks_maintained=True,geometry_before=body_stats(initial,n),
                   geometry_after=body_stats(created,n),history=after)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=created,targets=goals,shadows=shadows,depth_shadows=verification)
    out.with_suffix('.json').write_text(json.dumps(dict(metadata,edge_optimization=outcome,depth_states=depth),
                                                   indent=2),encoding='utf-8')
    print(json.dumps(outcome),flush=True)


def clear_overlaps(model,out,limit):
    metadata = json.loads(model.with_suffix('.json').read_bytes())
    n = metadata['n']
    with np.load(model) as archive:
        initial,targets,baseline,initial_walls = (archive[key] for key in
                                                  ('points','targets','shadows','depth_shadows'))
    states,edges = depth_route()
    left,right,axis = edges.T
    active = np.ones(len(initial),dtype=bool)
    walls = initial_walls.reshape(64,-1).copy()
    comparison = (walls[left]^walls[right]).sum(axis=1)
    start = comparison.copy()
    trace = []
    shaped = list_layers(initial,n).reshape(3,-1)
    mapper = np.stack([np.argsort(np.rot90(np.arange(n*n).reshape(n,n),-spin).ravel()) for spin in range(4)])
    slot = (initial[:,1]+n//2)//(n//3)
    home = pixel_ids(initial,n)+slot*n*n
    group = {i:np.flatnonzero(home==i) for i in np.unique(home)}
    course = poses(initial,n,metadata['moves'])
    anchors = np.stack([pixel_ids(course[i],n)+row*n*n for row,i in enumerate(metadata['checkpoints'])])
    counts = np.bincount(anchors.ravel(),minlength=len(anchors)*n*n)
    split,trim = mesh_guard(initial,n)
    mapped = np.stack([np.stack([np.rot90(view.reshape(n,n),-count).ravel() for count in range(4)])
                       for view in shaped])
    for step in range(limit):
        slabs,coords = np.nonzero(shaped)
        rays = mapper[states[:,slabs].T,coords[:,None]]
        views = mapped[np.arange(3)[None,:],states].sum(axis=1)
        alone = views[np.arange(64)[None,:],rays]==1
        source_ids,destination_ids = rays[:,left],rays[:,right]
        d_left,d_right = alone[:,left],alone[:,right]
        on_left = np.where(walls[right[None],source_ids],1,-1)*d_left
        on_right = np.where(walls[left[None],destination_ids],1,-1)*d_right
        changed = np.where((source_ids==destination_ids)&d_left&d_right,0,on_left+on_right)
        result = comparison+changed
        weak = np.partition(result,12,axis=1)[:,:13]
        previous = np.sort(comparison)[:13]
        gain = (weak.min(axis=1)-previous.min())*5.5+(weak.mean(axis=1)-previous.mean())
        gain += .035*(result.mean(axis=1)-comparison.mean())
        for i in np.argsort(-gain,kind='stable'):
            if gain[i]<.009:
                break
            bundled = group[slabs[i]*n*n+coords[i]]
            ids,amount = np.unique(anchors[:,bundled],return_counts=True)
            if np.any(counts[ids]<=amount) or split(bundled):
                continue
            active[bundled] = False
            trim(bundled)
            counts[ids] -= amount
            shaped[slabs[i],coords[i]] = False
            for spin,pixel in enumerate(mapper[:,coords[i]]):
                mapped[slabs[i],spin,pixel] = False
            picked = np.flatnonzero(alone[i])
            walls[picked,rays[i,picked]] = False
            comparison = result[i]
            np.testing.assert_array_equal(comparison,(walls[left]^walls[right]).sum(axis=1))
            if step%15==0 or step==limit-1:
                trace.append(dict(step=step+1,minimum=int(comparison.min()),removed_voxels=int((~active).sum())))
            break
        else:
            break
        if gain[i]<.009:
            break
    revised = initial[active]
    lineage = poses(revised,n,metadata['moves'])
    shadows = np.stack([project(lineage[i],n) for i in metadata['checkpoints']])
    np.testing.assert_array_equal(shadows,baseline)
    atlas,depth = depth_audit(revised,n)
    np.testing.assert_array_equal(atlas,walls.reshape(atlas.shape))
    evidence = dict(removed_voxels=int((~active).sum()),exact_staged_masks=True,
                    before=[int(start[axis==i].min()) for i in range(3)],
                    after=[int(comparison[axis==i].min()) for i in range(3)],
                    geometry_before=body_stats(initial,n),geometry_after=body_stats(revised,n),steps=trace)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=revised,targets=targets,shadows=shadows,depth_shadows=atlas)
    out.with_suffix('.json').write_text(json.dumps(dict(metadata,depth_states=depth,edge_guard=evidence),indent=2),
                                      encoding='utf-8')
    print(json.dumps(evidence),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--limit',type=int,default=175)
    p.add_argument('--exclude-model',type=Path)
    p.add_argument('--exclude-fragment',type=int)
    p.add_argument('--clear-overlaps',action='store_true')
    opt=p.parse_args()
    if (opt.exclude_model is None)!=(opt.exclude_fragment is None):
        p.error('Choose the original positions and a piece there together.')
    if opt.clear_overlaps:
        clear_overlaps(opt.model,opt.out,opt.limit)
    else:
        greedy(opt.model,opt.out,opt.limit,opt.exclude_model,opt.exclude_fragment)
