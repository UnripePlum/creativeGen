"""Tune the in-between physical projections while retaining the three Reef anchors."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from adaptive_motion import TILT, cast, motion_timing, sample, wall_change
from cinematic_take import ease
from optical_slab_refine import preserves_local_connectivity
from readable_reef import align_targets
from refine_parts import label_parts
from reef_routes import silhouette_stats, store_panel
from render import load_model, transform
from search import depth_audit, fit_exact, lattice, layer_mask, metrics, move, pixel_ids, poses, project, rotate

NEIGHBORS = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
PLANE = np.ones((3, 3), dtype=bool)


def projected_ids(course, route, n, phases, width):
    samples = []
    edge = width // 2
    slopes = np.tan(np.deg2rad(TILT))
    for start, (axis, layer, sign) in enumerate(route):
        use = layer_mask(course[start], n, axis, layer)
        for portion in phases:
            body = course[start].astype(np.float64)
            body[use] = rotate(body[use], axis, sign * portion * np.pi / 2)
            xy = np.rint(body[:, [0, 2]] - body[:, 1, None] * slopes).astype(int)
            assert np.abs(xy).max() <= edge
            samples.append((edge - xy[:, 1]) * width + edge + xy[:, 0])
    row = np.stack(samples).astype(np.int32)
    return row + width * width * np.arange(len(row), dtype=np.int32)[:, None]


def guide_fields(masks):
    bonuses = []
    for body in masks:
        joined = ndimage.binary_closing(body, structure=PLANE) | body
        index, count = ndimage.label(joined, PLANE)
        area = np.bincount(index[body], minlength=count + 1)
        area[0] = 0
        core = index == area.argmax()
        near, addresses = ndimage.distance_transform_edt(~core, return_indices=True)
        bridge = np.zeros_like(body)
        for label in np.argsort(area)[-4:]:
            if label == 0 or label == area.argmax() or area[label] < .025 * body.sum():
                continue
            outside = (index == label) & body
            position = np.unravel_index(np.where(outside, near, np.inf).argmin(), body.shape)
            if 2 < near[position] <= 8:
                anchor = addresses[:, position[0], position[1]]
                points = np.rint(np.linspace(anchor, position, 15)).astype(int)
                bridge[tuple(points.T)] = True
        bridge = ndimage.binary_dilation(bridge) & ~body
        unwanted = body & ~core & (near > 1.5)
        bonuses.append((unwanted, bridge, ~ndimage.binary_dilation(body, iterations=1)))
    return tuple(np.stack([row[i] for row in bonuses]).ravel() for i in range(3))


def carve(model, out):
    info = json.loads(model.with_suffix('.json').read_bytes())
    n, route, holds = (info[name] for name in ('n', 'moves', 'checkpoints'))
    with np.load(model) as saved:
        original, targets, exact = (saved[name] for name in ('points', 'targets', 'shadows'))
    full = lattice(n)
    old_ids = np.ravel_multi_index((original + n//2).T, (n,)*3)
    old = np.zeros(n**3, dtype=bool)
    old[old_ids] = True
    trial = ndimage.distance_transform_edt(~old.reshape((n,)*3)).ravel() <= 3.7
    course = poses(full[trial], n, route)
    anchor = np.stack([pixel_ids(course[i], n) for i in holds])
    inside = np.take_along_axis(exact.reshape(len(holds), -1), anchor, axis=1).all(axis=0)
    anchor = anchor[:, inside] + n*n*np.arange(len(holds))[:, None]
    points = full[trial][inside]
    home_ids = np.flatnonzero(trial)[inside]
    old_inside = old[home_ids]
    width = n + 34
    phases = (.16, .34, .5, .66, .84)
    ray = projected_ids([pose[inside] for pose in course], route, n, phases, width)
    rows = ray.shape[0]
    base = np.bincount(ray[:, old_inside].ravel(), minlength=rows*width*width)
    unwanted, bridge, outside = guide_fields((base>0).reshape(rows, width, width))
    out.mkdir(exist_ok=True, parents=True)
    for name, do_bridge in (('trim', False), ('bridge', True)):
        keep = old_inside.copy()
        support = np.bincount(anchor[:, keep].ravel(), minlength=len(holds)*n*n)
        present = base.copy()
        stock = np.pad(old.reshape((n,)*3), 1)
        coordinates = points + n//2
        removed, added = 0, 0
        for _ in range(18):
            # Protect contour rays shared by every original held view exactly.
            strength = 1.0 / np.maximum(1, present[ray])
            merit = (unwanted[ray] * strength - 1.4 * (~unwanted[ray] & (present[ray] == 1))).sum(axis=0)
            options = np.flatnonzero(keep & (merit > .22) & (support[anchor] > 1).all(axis=0))
            count = removed + added
            for i in options[np.argsort(-merit[options], kind='stable')[:95]]:
                r = ray[:, i]
                a = anchor[:, i]
                now = np.maximum(1, present[r])
                if (support[a] <= 1).any() or (unwanted[r]/now-1.4*(~unwanted[r] & (now == 1))).sum() < .22:
                    continue
                loc = coordinates[i]
                origin = (loc//(n//3))*(n//3)
                slot = np.pad(stock[tuple(slice(v+1, v+1+n//3) for v in origin)], 1)
                if not preserves_local_connectivity(slot, tuple(loc-origin+1)):
                    continue
                removed += 1
                keep[i] = False
                stock[tuple(loc+1)] = False
                support[a] -= 1
                present[r] -= 1
            if do_bridge:
                new_ray = present[ray] == 0
                merit = (2.9*(new_ray & bridge[ray]) - .85*(new_ray & outside[ray])).sum(axis=0)
                options = np.flatnonzero(~keep & (merit > .22))
                for i in options[np.argsort(-merit[options], kind='stable')[:75]]:
                    r = ray[:, i]
                    new = present[r] == 0
                    if (2.9*(new & bridge[r])-.85*(new & outside[r])).sum() < .22:
                        continue
                    loc = coordinates[i]
                    neighbor = loc + NEIGHBORS
                    same = np.all(neighbor//(n//3) == loc//(n//3), axis=1)
                    if not stock[tuple((neighbor[same]+1).T)].any():
                        continue
                    added += 1
                    keep[i] = True
                    stock[tuple(loc+1)] = True
                    support[anchor[:, i]] += 1
                    present[r] += 1
            if removed + added == count:
                break
        result = points[keep]
        travel = poses(result, n, route)
        held = np.stack([project(travel[i], n) for i in holds])
        np.testing.assert_array_equal(held, exact)
        if len(label_parts(result,n)) > len(label_parts(original,n)):
            raise RuntimeError('A motion edit created an isolated volume.')
        stack, depth = depth_audit(result,n)
        record = dict(removed=removed,added=added,volume=len(result),holds_preserved=True,
                      before_unwanted=int((unwanted & (base>0)).sum()),
                      after_unwanted=int((unwanted & (present>0)).sum()),
                      added_bridge=int((bridge & (present>0)).sum()))
        np.savez_compressed(out/name,points=result,targets=targets,shadows=held,depth_shadows=stack)
        (out/f'{name}.json').write_text(json.dumps(dict(info,motion_edit=record,depth_states=depth),indent=2),
                                      encoding='utf-8')
        print(name,record,flush=True)


def optical_plan(model, camera, out):
    info, scene, slots, _, _ = load_model(model,.055,(320,180),1,.62,'gallery',signed=True,
                                  tilt=TILT,protect_thin=True,framing=camera)
    route = info['moves']
    n = info['n']
    count = len(route)
    checkpoints = info['checkpoints']
    world = scene.faces
    normals = scene.normal
    scans = []
    out.mkdir(exist_ok=True, parents=True)
    for j,(axis,layer,sign) in enumerate(route):
        active = layer_mask(slots,n,axis,layer)
        fixed = scene.fixed_piece_buffers(world,active)
        scans.append(sample(scene,world,active,axis,sign,np.linspace(0,1,29),fixed,True))
        world,normals = transform(world,normals,active,axis,sign*np.pi/2)
        slots[active] = np.rint(rotate(slots[active],axis,sign*np.pi/2)).astype(slots.dtype)
    rest = [1]*(count+1)
    rest[0], rest[checkpoints[1]], rest[-1] = 26, 10, 33
    travel = np.array([sum(scan['wall_change']) for scan in scans])
    # Allocate more time to turns that move the contour farther.
    budget = np.clip(np.rint((.45+.55*travel/travel.mean())*19),12,27).astype(int)
    angles = [motion_timing(scan,.44,1.45,int(t))[1:-1].tolist() for scan,t in zip(scans,budget)]
    plan = dict(frame_budget=budget.tolist(),angles=angles,hold_frames=rest,arrival_frames=0,
                static_camera=True,scans=scans)
    (out/'flow.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print('Frames',plan['frame_budget'],plan['hold_frames'],flush=True)


def compact_routes(model, out):
    original = json.loads(model.with_suffix('.json').read_bytes())
    with np.load(model) as saved:
        data = {key:saved[key] for key in ('points','targets')}
    n = 27
    reference = np.stack([np.asarray(Image.fromarray(mask).convert('L').resize((n,n),Image.Resampling.LANCZOS))>=128
                          for mask in data['targets']])
    motions = list(product(range(3),(-1,0,1),(-1,1)))
    coarse = lattice(n)
    start = pixel_ids(coarse,n)
    first = [move(coarse,n,part) for part in motions]
    finalists = {2:[],3:[]}
    for i,a_state in enumerate(first):
        a = pixel_ids(a_state,n)
        for j,motion in enumerate(motions):
            if i^1 == j:
                continue
            b_state = move(a_state,n,motion)
            b = pixel_ids(b_state,n)
            _,visible,_ = fit_exact(np.stack((start,a,b)),reference,n)
            fit = metrics(visible,reference)
            finalists[2].append((float(.72*fit.min()+.28*fit.mean()),(i,j),1,fit.tolist()))
            for k,turn in enumerate(motions):
                if j^1 == k or len({motions[c][0] for c in (i,j,k)})<2:
                    continue
                c = pixel_ids(move(b_state,n,turn),n)
                for middle,ids in enumerate((a,b),1):
                    _,visible,_ = fit_exact(np.stack((start,ids,c)),reference,n)
                    fit = metrics(visible,reference)
                    finalists[3].append((float(.72*fit.min()+.28*fit.mean()),(i,j,k),middle,fit.tolist()))
    out.mkdir(exist_ok=True, parents=True)
    for length, rows in finalists.items():
        for rank,(score, route, middle, fit) in enumerate(sorted(rows,reverse=True)[:3],1):
            branch = out/f'{length}turn-{rank}'
            branch.mkdir(exist_ok=True)
            source = branch/'input'
            moves = [motions[i] for i in route]
            meta = dict(original,moves=moves,checkpoints=[0,middle,length],coarse_viability=fit)
            np.savez_compressed(source,**data)
            source.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
            print(branch.name,score,moves,middle,flush=True)
            align_targets(source.with_suffix('.npz'),branch,23)


def paired_plan(model, camera, out):
    info,scene,tags,_,_ = load_model(model,.055,(320,180),1,.62,'gallery',signed=True,
                                      tilt=TILT,protect_thin=True,framing=camera)
    with np.load(model) as saved:
        asset = {key:saved[key] for key in saved.files}
    prefix = info['moves'][:info['checkpoints'][1]]
    pair = [[0,-1,-1],[0,0,-1]]
    revised = prefix+pair
    new_anchor = [0,len(prefix),len(revised)]
    source = poses(asset['points'],scene.n,info['moves'])
    actual = poses(asset['points'],scene.n,revised)
    for before,after in zip(info['checkpoints'],new_anchor):
        np.testing.assert_array_equal(source[before],actual[after])
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'shortened.npz',**asset)
    (out/'shortened.json').write_text(json.dumps(dict(info,moves=revised,checkpoints=new_anchor),indent=2),
                                      encoding='utf-8')
    mesh,normal = scene.faces,scene.normal
    for axis,layer,sign in prefix:
        active = layer_mask(tags,scene.n,axis,layer)
        mesh,normal = transform(mesh,normal,active,axis,sign*np.pi/2)
        tags[active] = np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    parts = [layer_mask(tags,scene.n,axis,layer) for axis,layer,_ in pair]
    assert not (parts[0]&parts[1]).any()
    fixed = scene.fixed_piece_buffers(mesh,parts[0]|parts[1])
    axis = pair[0][0]
    clearance = min(float((scene.n/6-np.abs(mesh[group,:,axis]-tags[group,None,axis])).min())
                    for group in parts)
    assert clearance >= .055/2-1e-5

    def choreography(t, offset):
        early = ease(np.clip(t/(1-abs(offset)),0,1))
        late = ease(np.clip((t-abs(offset))/(1-abs(offset)),0,1))
        return np.stack((early,late) if offset>=0 else (late,early),axis=-1)

    def statistics(pictures):
        details = np.asarray([silhouette_stats(mask) for mask in pictures])
        steps = np.asarray([wall_change(a,b) for a,b in zip(pictures,pictures[1:])])
        common = pictures[0]&pictures[-1]
        retained = np.array([(mask&common).sum()/common.sum() for mask in pictures])
        return dict(mean_detached=float(details[:,1].mean()),peak_detached=float(details[:,1].max()),
                    peak_detached_rectangle=float(details[:,0].max()),wall_path=float(steps.sum()),
                    p95_jump=float(np.quantile(steps,.95)),mean_common_retention=float(retained.mean()),
                    min_common_retention=float(retained.min()))

    baseline=[]
    world,direction,slots=mesh,normal,tags.copy()
    for axis,layer,sign in info['moves'][len(prefix):]:
        use=layer_mask(slots,scene.n,axis,layer)
        buffers=scene.fixed_piece_buffers(world,use)
        baseline.extend(cast(scene,world,use,axis,sign,t,buffers)[::3,::3].copy()
                        for t in np.linspace(0,1,9)[:-1])
        world,direction=transform(world,direction,use,axis,sign*np.pi/2)
        slots[use]=np.rint(rotate(slots[use],axis,sign*np.pi/2)).astype(slots.dtype)
    baseline.append(cast(scene,world,use,axis,sign,0,None)[::3,::3].copy())
    panels=[('Previous four turns',baseline)]
    finding=dict(original=statistics(baseline))
    # Both orders, overlapping variations and simultaneous rotation use the same 33 sampled instants.
    values = np.linspace(0,1,33)
    budget = [27,19,22,45]
    options = [('side-first',.23),('simultaneous',0.),('center-first',-.23),
               ('side-then-center',.50),('center-then-side',-.50)]
    for name,offset in options:
        wall=[]
        for angles in choreography(values,offset):
            form,normals=mesh,normal
            for (axis,_,sign),group,fraction in zip(pair,parts,angles):
                form,normals=transform(form,normals,group,axis,sign*fraction*np.pi/2)
            wall.append(cast(scene,form,parts[0]|parts[1],pair[0][0],1,0,fixed)[::3,::3].copy())
        np.testing.assert_array_equal(wall[0],baseline[0])
        np.testing.assert_array_equal(wall[-1],baseline[-1])
        finding[name]=statistics(wall)
        panels.append((name,wall))
        angles = [ease(np.linspace(0,1,frames+2))[1:-1].tolist() for frames in budget[:3]]
        angles.append(choreography(np.linspace(0,1,budget[-1]+2)[1:-1],offset).tolist())
        plan=dict(turn_groups=[1,1,1,2],frame_budget=budget,hold_frames=[27,1,1,10,0,34],
                  arrival_frames=0,static_camera=True,angles=angles)
        (out/f'{name}.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
        print(name,finding[name],flush=True)
    (out/'comparison.json').write_text(json.dumps(dict(named_positions_exact=True,min_side_clearance=clearance,
                                                        profiles=finding),indent=2),encoding='utf-8')
    store_panel(panels,out/'same-geometry-transitions.jpg')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--plan',type=Path,metavar='CAMERA')
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--pair',type=Path,metavar='CAMERA')
    args = parser.parse_args()
    if args.plan:
        optical_plan(args.model,args.plan,args.out)
    elif args.compact:
        compact_routes(args.model,args.out)
    elif args.pair:
        paired_plan(args.model,args.pair,args.out)
    else:
        carve(args.model,args.out)

