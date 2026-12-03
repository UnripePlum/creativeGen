"""Join visible 3D fragments with tapered ribs under a tight shadow allowance."""

import argparse
import heapq
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from organic_hull import body_stats
from search import depth_audit, lattice, metrics, pixel_ids, poses, project


def shortest(seed,destinations,cost):
    size = seed.shape[0]
    total = np.full(seed.shape,np.inf)
    total[seed] = 0.
    path = np.full((*seed.shape,3),-1,dtype=np.int16)
    queue = [(0.,int(x),int(y),int(z)) for x,y,z in np.argwhere(seed)]
    heapq.heapify(queue)
    seen = np.zeros_like(seed)
    steps = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
    while queue:
        base,x,y,z = heapq.heappop(queue)
        if seen[x,y,z]:
            continue
        seen[x,y,z] = True
        if destinations[x,y,z]:
            track = [(x,y,z)]
            while not seed[x,y,z]:
                x,y,z = path[x,y,z]
                track.append((x,y,z))
            return np.asarray(track)
        for dx,dy,dz in steps:
            u,v,w = x+dx,y+dy,z+dz
            if not (0<=u<size and 0<=v<size and 0<=w<size) or seen[u,v,w]:
                continue
            weight = base+cost[u,v,w]
            if weight<total[u,v,w]:
                total[u,v,w] = weight
                path[u,v,w] = (x,y,z)
                heapq.heappush(queue,(weight,u,v,w))
    return np.empty((0,3),dtype=int)


def connect(volume,legal,cost,n,radius):
    slab = n//3
    output = volume.copy()
    joined = 0
    for root in product(range(0,n,slab),repeat=3):
        around = tuple(slice(i,i+slab) for i in root)
        chunk = output[around]
        can = legal[around]
        weight = cost[around]
        search = lambda volume: ndimage.label(volume)[0]
        allowed_clusters = search(can)
        for basin in np.unique(allowed_clusters[chunk]):
            if not basin:
                continue
            region = allowed_clusters==basin
            groups = search(chunk&region)
            sizes = np.bincount(groups.ravel())[1:]
            while len(sizes)>1:
                number = sizes.argmax()+1
                start = groups==number
                end = (groups!=0)&~start
                course = shortest(start,end,np.where(region,weight,np.inf))
                if not len(course):
                    raise RuntimeError('Connectivity search did not reach the other component in the same legal basin')
                rib = np.zeros_like(chunk)
                rib[tuple(course.T)] = True
                if radius:
                    reach = ndimage.distance_transform_edt(~rib)
                    anchor = ndimage.distance_transform_edt(~(start|end))
                    widen = np.clip(2.0-.20*anchor,.72,2.0)*radius
                    rib |= (reach<=widen)&region
                joined += 1
                chunk |= rib
                groups = search(chunk&region)
                sizes = np.bincount(groups.ravel())[1:]
    return output,joined


def run(model,out):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as arrays:
        before,targets,held = arrays["points"],arrays["targets"],arrays["shadows"]
    full = lattice(n)
    route = poses(full,n,spec["moves"])
    rays = np.stack([pixel_ids(route[i],n) for i in spec["checkpoints"]])
    admitted = np.stack([ndimage.distance_transform_edt(~m) for m in held])
    appeared = ndimage.binary_fill_holes
    holes = np.stack([appeared(m)&~m for m in held])
    touches = np.take_along_axis(holes.reshape(len(holes),-1),rays,axis=1).any(axis=0)
    distance = np.take_along_axis(admitted.reshape(len(admitted),-1),rays,axis=1)
    original = np.zeros((n,)*3,dtype=bool)
    original[tuple((before+n//2).T)] = True
    entry = np.array([1.014,.95,1.12])[:len(held)]
    optical_cost = (distance*entry[:,None]).sum(axis=0)
    base = body_stats(before,n)
    outcome = []
    out.mkdir(parents=True,exist_ok=True)
    for name,spill,rib in (("exact",0.,.78),("narrow",1.,.78),("tapered",1.43,1.),("long",2.05,1.)):
        legal = ((distance<=spill).all(axis=0)&~touches).reshape((n,)*3)|original
        cost = np.where(original,.035,1+2.5*optical_cost.reshape((n,)*3))
        body,count = connect(original,legal,cost,n,rib)
        updated = full[body.ravel()]
        itinerary = poses(updated,n,spec["moves"])
        seen = np.stack([project(itinerary[i],n) for i in spec["checkpoints"]])
        assert not np.any(seen&holes)
        depth,audit = depth_audit(updated,n)
        info = dict(name=name,covered_baseline=metrics(seen,held).tolist(),target_iou=metrics(seen,targets).tolist(),
                    off_target_additions=(seen&~held).sum(axis=(1,2)).tolist(),ribs=count,
                    base=base,geometry=body_stats(updated,n),marginal_shadow_distance=spill)
        notes = dict(spec,sculpted_ribs=info,iou=info['target_iou'],depth_states=audit)
        (out/f'{name}.json').write_text(json.dumps(notes,indent=2),encoding="utf-8")
        np.savez_compressed(out/f'{name}.npz',points=updated,targets=targets,shadows=seen,depth_shadows=depth)
        outcome.append(info)
        print(json.dumps(info),flush=True)
    (out/'comparison.json').write_text(json.dumps(outcome,indent=2),encoding="utf-8")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    run(args.model,args.out)
