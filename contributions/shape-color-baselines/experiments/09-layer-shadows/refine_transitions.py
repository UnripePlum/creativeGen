"""Refine the sculpture for the angles between its three target silhouettes."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from organic_hull import body_stats
from refine_parts import label_parts
from render import load_model, transform
from search import depth_audit, layer_mask, metrics, pixel_ids, poses, rotate


TRAIN = (.22, .50, .78)
CHECK = (.11, .35, .64, .89)
TILT = (.65, .55)
NORMALS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])


def surface_rays(points, slope, scale=1):
    x, y, z = points.T
    return np.rint(np.stack((x-y*slope[0], -z+y*slope[1]), axis=-1)*scale).astype(np.int32)


def transition_rays(points, n, recipe, size):
    slope = np.tan(np.deg2rad(TILT))
    corners = .44*np.array(list(product((-1,1), repeat=3)))
    steps = poses(points, n, recipe)
    offsets = np.array(list(product(range(5), repeat=2)), dtype=np.int16)
    midpoint = (size-1)//2
    arrays = []
    for (axis, layer, sign), initial in zip(recipe, steps):
        active = layer_mask(initial, n, axis, layer)
        for part in TRAIN:
            angle = sign*part*np.pi/2
            xy = initial.astype(np.float32)
            xy[active] = rotate(xy[active], axis, angle)
            projected = surface_rays(xy, slope, 2)+midpoint
            # The projected cell footprint is bounded by its eight rotated corners.
            # This raster is used to rank edits; the validation casts triangular surfaces.
            one = np.stack([corners, rotate(corners, axis, angle)])
            outline = np.stack((one[...,0]-one[...,1]*slope[0], -one[...,2]+one[...,1]*slope[1]), axis=-1)
            radius = np.max(abs(outline), axis=1)*2
            extent = radius[active.astype(int)]
            lower = np.ceil(projected-extent).astype(int)
            upper = np.floor(projected+extent).astype(int)
            samples = lower[:,None]+offsets
            valid = ((samples>=0)&(samples<size)&(samples<=upper[:,None])).all(axis=2)
            rays = samples[...,1]*size+samples[...,0]
            arrays.append(np.where(valid,rays,size*size).astype(np.int32))
    return np.stack(arrays)


def anchors(points, n, recipe, held):
    slope = np.tan(np.deg2rad(TILT))
    zero = n//2
    fields = []
    for index, values in enumerate(poses(points,n,recipe)):
        if index in held:
            fields.append(pixel_ids(values,n))
            xy = (surface_rays(values,slope)+zero).clip(0,n-1)
            fields.append(xy[:,1]*n+xy[:,0])
    return np.stack(fields)


def occupancy_map(rays, selected, size):
    return np.stack([np.bincount(row[selected].ravel(),minlength=size) for row in rays]).astype(np.int32)


def largest(mask):
    groups, count = ndimage.label(mask, np.ones((3,3),dtype=bool))
    if not count:
        return mask
    populations = np.bincount(groups.ravel())
    populations[0] = 0
    return populations[groups]>=max(1,.13*populations.max())


def penalties(reference, endpoints, size):
    signed = []
    for index, counts in enumerate(reference):
        step = index//len(TRAIN)
        admissible = ndimage.distance_transform_edt(~(endpoints[step] | endpoints[step+1]))
        mask = counts[:-1].reshape(size,size)>0
        joined = ndimage.binary_closing(mask,iterations=2)|mask
        essential = largest(joined)
        near = ndimage.distance_transform_edt(~essential)
        distance = ndimage.distance_transform_edt(essential)
        line = ndimage.binary_opening(essential,iterations=2)
        cost = np.zeros_like(distance)
        cost[mask&~line] = .45
        cost[near>1.0] += .85+np.minimum(.9,near[near>1.0]/9.)
        cost[mask] += .65*np.minimum(1.,np.maximum(0.,(admissible[mask]-5.)/8.))
        cost[distance>=3.0] -= 1.2
        gaps = essential&~mask&(distance>=2)&(distance<7)
        cost[gaps] -= .43
        cost /= max(1,mask.sum())
        signed.append(np.append(cost.ravel(),0.))
    return np.asarray(signed,dtype=np.float32)


def neighbors(points, n):
    lookup = {tuple(point): index for index, point in enumerate(points)}
    cubies = (points+n//2)//(n//3)
    adjacency = []
    for i, point in enumerate(points):
        ids = [lookup.get(tuple(point+direction),-1) for direction in NORMALS]
        adjacency.append(np.array([j for j in ids if j>=0 and (cubies[i]==cubies[j]).all()],dtype=np.int32))
    return adjacency


def removable(i, adjacent, selected):
    ring = [int(j) for j in adjacent[i] if selected[j]]
    if len(ring)<2:
        return True
    seen = {i,ring[0]}
    edge = {ring[0]}
    for _ in range(4):
        edge = {int(j) for node in edge for j in adjacent[node] if selected[j] and j not in seen}
        seen.update(edge)
        if all(j in seen for j in ring):
            return True
        if not edge:
            return False
    return False


def propose(points, initial, info, rounds, penalty_weight, keep_all):
    n,recipe,held = info['n'],info['moves'],info['checkpoints']
    size = 2*n+7
    locked = anchors(points,n,recipe,list(range(len(recipe)+1)) if keep_all else held)
    coverage = occupancy_map(locked,initial,n*n)
    arc = transition_rays(points,n,recipe,size)
    coverage_arc = occupancy_map(arc,initial,size*size+1)
    masks = []
    for pose in poses(points[initial],n,recipe):
        aim = surface_rays(pose,np.tan(np.deg2rad(TILT)),2)+(size-1)//2
        aim = aim.clip(0,size-1)
        mask = np.zeros((size,size),dtype=bool)
        mask[aim[:,1],aim[:,0]] = True
        masks.append(ndimage.binary_dilation(mask))
    aim = penalties(coverage_arc, masks, size)
    adjacent = neighbors(points,n)
    admissible = np.all(coverage[np.arange(len(locked))[:,None],locked]>0,axis=0)
    selected = initial.copy()
    static_rows = np.arange(len(locked))
    dynamic_rows = np.arange(len(arc))[:,None]
    base_cost = float((aim*(coverage_arc>0)).sum())
    normalized_mass = penalty_weight/max(1,initial.sum())
    weighted = aim[dynamic_rows[:,None],arc]
    trace = []
    for k in range(rounds):
        removed, added = 0, 0
        for add in ((False,) if not k else (False,True)):
            flags = ~selected&admissible if add else selected
            ids = np.flatnonzero(flags)
            visited = coverage_arc[dynamic_rows[:,None],arc[:,ids]]
            change = (weighted[:,ids]*(visited==int(not add))).sum(axis=(0,2))
            merit = -change-normalized_mass if add else change+normalized_mass
            for order in np.argsort(merit)[-220:][::-1]:
                if merit[order]<=1e-8:
                    break
                i = int(ids[order])
                held_rays = locked[:,i]
                view_rays = arc[:,i]
                if add:
                    if not selected[adjacent[i]].any():
                        continue
                else:
                    if (coverage[static_rows,held_rays]<=1).any() or not removable(i,adjacent,selected):
                        continue
                current = coverage_arc[dynamic_rows,view_rays]
                shift = (weighted[:,i]*(current==int(not add))).sum()
                if (shift+normalized_mass)*(1 if add else -1)>=-1e-8:
                    continue
                change_sign = 1 if add else -1
                selected[i] = add
                coverage[static_rows,held_rays]+=change_sign
                np.add.at(coverage_arc,(dynamic_rows,view_rays),change_sign)
                added+=int(add)
                removed+=int(not add)
        reference = occupancy_map(locked,initial,n*n)>0
        np.testing.assert_array_equal(coverage>0,reference)
        loss = float((aim*(coverage_arc>0)).sum())
        trace.append(dict(round=k+1,cost=loss,added=added,removed=removed,volume=int(selected.sum())))
        print(trace[-1],flush=True)
        if not (removed or added):
            break
    return selected, dict(before=base_cost,after=trace[-1]['cost'],trace=trace,all_quarter_turn_poses_locked=keep_all)


def ft_stats(mask):
    measured = mask|ndimage.binary_closing(mask,iterations=2)
    area = np.count_nonzero(measured)
    largest_shape = largest(measured)
    deposits = int((mask&~largest_shape).sum())
    protrusions = int((mask&~ndimage.binary_opening(measured,iterations=3)).sum())
    return [area,deposits,protrusions]


def compare(model, framing, box, fractions, save):
    info,scene,tags,_,targets = load_model(model,.055,box,1,.62,'gallery',signed=True,
                                         tilt=TILT,penumbra=.29,protect_thin=True,soft_normals=True,
                                         framing=framing,cavity_strength=.48)
    scene.environment = 'patina'
    scene.prepare_satin()
    path = info['moves']
    body, normal = scene.faces,scene.normal
    identified, data, mid = [], [], []
    for i in range(len(path)+1):
        if i in info['checkpoints']:
            scene.render(body,normal)
            mask = scene.wall_mask()
            identified.append(dict(state=i,iou=float(metrics(mask[None],targets[info['checkpoints'].index(i),None])[0])))
        if i==len(path):
            break
        axis,layer,sign = path[i]
        active = layer_mask(tags,scene.n,axis,layer)
        cached = scene.fixed_piece_buffers(body,active)
        for part in fractions:
            adjusted,direction = transform(body,normal,active,axis,sign*part*np.pi/2)
            image = scene.render(adjusted,direction,fixed=cached)
            # Independent high-resolution shadow cast, acquired before the camera is composed.
            mask = scene.shadow.copy()
            data.append(dict(turn=i+1,fraction=part,stats=ft_stats(mask)))
            if save and part in (.35,.64):
                mid.append(image)
        body,normal = transform(body,normal,active,axis,sign*np.pi/2)
        tags[active] = np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    return dict(anchors=identified,check=data), mid


def refine(model, donor, framing, out, rounds, penalty_weight, keep_all):
    info = json.loads(model.with_suffix('.json').read_bytes())
    with np.load(model) as archive:
        base,targets = archive['points'],archive['targets']
    with np.load(donor) as archive:
        extra = archive['points']
    points,inverse = np.unique(np.concatenate((base,extra)),axis=0,return_inverse=True)
    initial = np.zeros(len(points),dtype=bool)
    initial[inverse[:len(base)]] = True
    selected, design = propose(points,initial,info,rounds,penalty_weight,keep_all)
    modified = points[selected]
    n = info['n']
    original_count = len(label_parts(base,n))
    if len(label_parts(modified,n))>original_count:
        raise RuntimeError('A transition adjustment split a solid part.')
    out.mkdir(parents=True,exist_ok=True)
    shadows,atlas = depth_audit(modified,n)
    held = anchors(modified,n,info['moves'],info['checkpoints'])[::2]
    masks = occupancy_map(held,np.ones(len(modified),dtype=bool),n*n).reshape(-1,n,n)>0
    info.update(transition_refinement=design,iou=metrics(masks,targets).tolist(),depth_states=atlas)
    stem = out/'refined.npz'
    stem.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    np.savez_compressed(stem,points=modified,targets=targets,shadows=masks,depth_shadows=shadows)
    left,before = compare(model,framing,(512,288),CHECK,True)
    right,after = compare(stem,framing,(512,288),CHECK,True)
    height = 26+144*7
    sheet = Image.new('RGB',(1024,height),'#131e24')
    draw = ImageDraw.Draw(sheet)
    draw.text((12,8),'Original · 31.5° and 57.6°',fill='#f0dfc1')
    draw.text((524,8),'Refined · exactly the same rotation angles',fill='#f0dfc1')
    for i,(a,b) in enumerate(zip(before,after)):
        y,x = divmod(i,2)
        sheet.paste(a.resize((256,144)),(256*x,26+144*y))
        sheet.paste(b.resize((256,144)),(512+256*x,26+144*y))
    sheet.save(out/'during-turns.jpg',quality=92)
    audit = dict(optimization=design,training_degrees=(90*np.array(TRAIN)).tolist(),
                 independent_degrees=(90*np.array(CHECK)).tolist(),
                 before_geometry=body_stats(base,n),after_geometry=body_stats(modified,n),before=left,after=right)
    (out/'transitions.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print({k:v for k,v in audit.items() if k not in ('before','after','optimization')},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('donor',type=Path)
    parser.add_argument('framing',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--rounds',type=int,default=6)
    parser.add_argument('--mass',type=float,default=.011)
    parser.add_argument('--all',action='store_true')
    args = parser.parse_args()
    refine(args.model,args.donor,args.framing,args.out,args.rounds,args.mass,args.all)
