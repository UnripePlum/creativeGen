"""Build different rounded solids with the same three optical projections."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from refine_parts import label_parts
from search import coverage, depth_audit, lattice, pixel_ids, poses, project


def slot_distance(allowed,n):
    slot = n//3
    depth = np.zeros_like(allowed,dtype=np.float32)
    for x in range(0,n,slot):
        for y in range(0,n,slot):
            for z in range(0,n,slot):
                region = tuple(slice(v,v+slot) for v in (x,y,z))
                mask = allowed[region]
                distance = ndimage.distance_transform_edt(np.pad(mask,1))
                depth[region] = distance[1:-1,1:-1,1:-1]
    return depth


def body_stats(points,n):
    parts = label_parts(points,n)
    seam = []
    for p in parts:
        solid = np.zeros((n,n,n),dtype=bool)
        solid[tuple((p[0]+n//2).T)] = True
        discrete = np.pad(solid,1)
        seam.append(sum(np.count_nonzero(np.diff(discrete,axis=d)) for d in range(3)))
    boundary = sum(seam)
    sizes = [m[1] for m in parts]
    return dict(voxels=len(points),components=len(seam),fragments_under_16=int(sum(s<16 for s in sizes)),
                exposed_voxel_faces=int(boundary),surface_per_volume=float(boundary/len(points)))


def select(points,n,maps,whitelist,depth,start,expansion,seed):
    rng = np.random.default_rng(seed)
    slot = n//3
    rays = maps[:,whitelist]
    local = points[whitelist]
    av = local+n//2
    visible = depth[whitelist]
    covered = visible>=start
    place_index = np.flatnonzero(whitelist)
    lookup = np.full(n**3,-1,dtype=int)
    lookup[place_index] = np.arange(len(place_index))
    sphere = np.indices((2*expansion+1,)*3).reshape(3,-1).T-expansion
    sphere = sphere[(sphere*sphere).sum(axis=1)<=expansion*expansion]
    row = np.arange(len(maps))
    weights = .041*visible+rng.random(len(visible))*.006
    outline = coverage(rays,covered,n).reshape(len(maps),n*n)
    for _ in range(int(whitelist.sum())):
        gap = ~np.take_along_axis(outline,rays,axis=1)
        count = gap.sum(axis=0)
        if not np.any(count):
            break
        candidates = count+weights
        pick = int(candidates.argmax())
        if not count[pick]:
            break
        patch = av[pick]+sphere
        keep = np.all(patch//slot==av[pick]//slot,axis=1)
        patch = patch[keep]
        indexes = lookup[np.ravel_multi_index(patch.T,(n,)*3)]
        indexes = indexes[indexes>=0]
        covered[indexes] = True
        outline[row[:,None],rays[:,indexes]] = True
    return local[covered]


def compare(model,out):
    data = json.loads(model.with_suffix(".json").read_bytes())
    n = data["n"]
    with np.load(model) as pose:
        base,targets,beams = pose["points"],pose["targets"],pose["shadows"]
    lattice_points = lattice(n)
    states = poses(lattice_points,n,data["moves"])
    coordinates = np.stack([pixel_ids(states[j],n) for j in data["checkpoints"]])
    possible = np.take_along_axis(beams.reshape(len(beams),-1),coordinates,axis=1).all(axis=0)
    distance = slot_distance(possible.reshape((n,)*3),n).ravel()
    out.mkdir(parents=True,exist_ok=True)
    original = body_stats(base,n)
    trial = []
    for label,core,grow in (("seeded",2.7,1),("rounded-core",2.7,3),("dense-core",1.8,4),("solid",1.0,0)):
        coarse = select(lattice_points,n,coordinates,possible,distance,core,grow,1403)
        journey = poses(coarse,n,data["moves"])
        see = np.stack([project(journey[p],n) for p in data["checkpoints"]])
        np.testing.assert_array_equal(see,beams)
        arcs,audit = depth_audit(coarse,n)
        stats = body_stats(coarse,n)
        record = dict(data)
        record.update(depth_states=audit,organic_hull=dict(name=label,prior=original,geometry=stats,
                                                          growth=grow,core_distance=core))
        stem = out/label
        stem.with_suffix(".json").write_text(json.dumps(record,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=coarse,targets=targets,shadows=beams,depth_shadows=arcs)
        trial.append(dict(name=label,**stats,unique=audit["unique"]))
    summary = dict(base=original,exact_named_projections=True,allowed_count=int(possible.sum()),
                   variants=trial)
    (out/"comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    compare(a.model,a.out)
