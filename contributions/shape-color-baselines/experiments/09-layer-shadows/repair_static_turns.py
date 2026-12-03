"""Find hidden material that makes sampled silent turns visibly change the shadow."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from search import depth_audit, lattice, pixel_ids, poses, project


def space(points,n,allowed):
    width = n//3
    volume = np.zeros((n,n,n),dtype=bool)
    volume[tuple((points+n//2).T)] = True
    neighbors = np.zeros_like(volume)
    for x in range(0,n,width):
        for y in range(0,n,width):
            for z in range(0,n,width):
                region = (slice(x,x+width),slice(y,y+width),slice(z,z+width))
                neighbors[region] = ndimage.binary_dilation(volume[region])
    return (neighbors & ~volume & allowed.reshape(volume.shape)).ravel()


def repair(model,cases,out,maximum):
    metadata = json.loads(model.with_suffix(".json").read_bytes())
    records = json.loads(cases.read_bytes())
    with np.load(model) as data:
        points,targets,expected = data["points"],data["targets"],data["shadows"]
    n = metadata["n"]
    full = lattice(n)
    state = poses(full,n,metadata["moves"])
    snapshots = np.stack([pixel_ids(state[i],n) for i in metadata["checkpoints"]])
    # Only enter rays already blocked in every main shot.
    allowed = np.take_along_axis(expected.reshape(len(expected),-1),snapshots,axis=1).all(axis=0)
    eligible = space(points,n,allowed)
    candidates = full[eligible]
    if not len(records) or not len(candidates):
        raise ValueError("The experiment requires silent turns and adjacent hidden material")
    before,after = [],[]
    maps = []
    for case in records:
        pair = poses(points,n,case["actions"])[-2:]
        first,last = [project(v,n).ravel() for v in pair]
        np.testing.assert_array_equal(first,last)
        before.append(first)
        after.append(last)
        possible = poses(candidates,n,case["actions"])[-2:]
        maps.append(np.stack([pixel_ids(p,n) for p in possible]))
    before,after = np.stack(before),np.stack(after)
    maps = np.stack(maps)
    p,q = maps.transpose(1,0,2)
    rows = np.arange(len(records))[:,None]
    additions = []
    selected = np.zeros(len(candidates),dtype=bool)
    for _ in range(maximum):
        a,b = before[rows,p],after[rows,q]
        aa,bb = after[rows,p],before[rows,q]
        delta = (~a)*(1-2*aa) + (~b)*(1-2*bb)
        delta = np.where(p==q,-(a^b).astype(np.int8),delta)
        change = np.count_nonzero(before^after,axis=1)
        projected = change[:,None]+delta
        repair_count = (projected>0).sum(axis=0)
        repair_count[selected] = -1
        pick = int(repair_count.argmax())
        if repair_count[pick]<=np.count_nonzero(change):
            break
        selected[pick] = True
        before[rows.ravel(),p[:,pick]] = True
        after[rows.ravel(),q[:,pick]] = True
        count = int(np.count_nonzero(np.any(before^after,axis=1)))
        additions.append(dict(voxel=candidates[pick].tolist(),resolved=count))
    body = np.concatenate([points,candidates[selected]])
    actual = poses(body,n,metadata["moves"])
    checked = np.stack([project(actual[i],n) for i in metadata["checkpoints"]])
    np.testing.assert_array_equal(checked,expected)
    repaired, depth = depth_audit(body,n)
    diagnostic = dict(cases=len(records),eligible=len(candidates),added=len(additions),
                      unresolved=len(records)-(additions[-1]["resolved"] if additions else 0),
                      silhouette_preserved=True,
                      held_all_material=sum(r["moving_voxels"]==0 for r in records),
                      moving_material_fully_hidden=sum(r["moving_voxels"]>0 and
                          r["outside_held_shadow_before"]==r["outside_held_shadow_after"]==0 for r in records),
                      notes=additions)
    metadata.update(depth_states=depth,static_turn_repair=diagnostic)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    np.savez_compressed(out,points=body,targets=targets,shadows=expected,depth_shadows=repaired)
    print(json.dumps({k:v for k,v in diagnostic.items() if k!="notes"}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("exceptions",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--max-voxels",type=int,default=40)
    args = parser.parse_args()
    repair(args.model,args.exceptions,args.out,args.max_voxels)
