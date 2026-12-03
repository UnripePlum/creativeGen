"""Clean rotating layers and their wall masks with an orbit-wise perimeter penalty."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from depth_search import relief_geometry
from detail_orbits import compatible_forms, list_layers, quality
from orbit_search import orbits
from search import contact_sheet, depth_audit, metrics, poses, project


def artifact_counts(masks):
    counts = []
    for mask in masks:
        labels,_ = ndimage.label(mask,np.ones((3,3),dtype=bool))
        sizes = np.bincount(labels.ravel())[1:]
        counts.append(int(sizes[sizes<=12].sum()))
    return counts


def edge_cost(bits,n):
    wall = bits.reshape(-1,n,n).astype(np.float32)
    occupied = ndimage.convolve(wall,np.array([[[0,1,0],[1,0,1],[0,1,0]]],dtype=np.float32),mode="constant")
    return (4-2*occupied).reshape(len(bits),n*n)


def place(parts,walls,rows,pixels,centers,part_bit,wall_bit):
    parts[:,pixels] = part_bit[rows].reshape(len(rows),len(parts),4).transpose(1,0,2)
    walls[:,pixels] = wall_bit[rows].reshape(len(rows),len(walls),4).transpose(1,0,2)
    parts[:,parts.shape[1]//2],walls[:,walls.shape[1]//2] = centers


def run(model,out,sweeps):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as data:
        targets,old,baseline = data["targets"],data["shadows"],data["points"]
    area = orbits(n)
    axis,_ = np.divmod(area,n)
    parity = (axis+area%n)%2
    assert np.all(parity==parity[:,:1])
    blocks = [area[parity[:,0]==i] for i in range(2)]
    code,wall_bit,bias = compatible_forms(spec["moves"],spec["checkpoints"])
    part_bit = ((code[:,None] >> np.arange(12))&1).astype(np.float32)
    base = list_layers(baseline,n).reshape(3,-1)
    walls = old.reshape(len(old),-1)
    mid = (base[:,base.shape[1]//2],walls[:,walls.shape[1]//2])
    flat = targets.reshape(len(targets),-1)
    relative = flat.any(axis=0) & ~flat.all(axis=0)
    base_wall = artifact_counts(old)
    base_parts = artifact_counts(base.reshape(3,n,n))
    options = []
    for lam_w,lam_p in ((.06,.04),(.12,.08),(.18,.15),(.25,.22),(.31,.32),(.45,.42)):
        parts,wall = base.copy(),walls.copy()
        for _ in range(sweeps):
            for pixels in blocks:
                edge_wall = edge_cost(wall,n)
                edge_part = edge_cost(parts,n)
                wall_cost = np.where(flat,-(1+.5*relative),1.20+.45*relative)+lam_w*edge_wall
                orbit_wall = wall_cost[:,pixels].transpose(1,0,2).reshape(len(pixels),-1).astype(np.float32)
                orbit_parts = edge_part[:,pixels].transpose(1,0,2).reshape(len(pixels),-1)
                loss = orbit_wall@wall_bit.T+lam_p*(orbit_parts@part_bit.T)+bias
                place(parts,wall,loss.argmin(axis=1),pixels,mid,part_bit,wall_bit)
        body = relief_geometry(parts.reshape(3,n,n),n)
        route = poses(body,n,spec["moves"])
        seen = np.stack([project(route[i],n) for i in spec["checkpoints"]])
        np.testing.assert_array_equal(seen,wall.reshape((-1,n,n)))
        report = dict(wall_regularization=lam_w,layer_regularization=lam_p,
                      wall_speck_pixels=artifact_counts(seen),layer_speck_pixels=artifact_counts(parts.reshape(3,n,n)),
                      **quality(seen,targets))
        options.append((report,body,seen))
    out.mkdir(parents=True,exist_ok=True)
    for i,(record,body,seen) in enumerate(options):
        stem = out/f"smooth-{i+1}"
        packed,audit = depth_audit(body,n)
        metadata = dict(spec)
        metadata.update(iou=record["iou"],depth_states=audit,perimeter=record)
        stem.with_suffix(".json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=body,targets=targets,shadows=seen,depth_shadows=packed)
        contact_sheet(targets,seen,n,spec["labels"],stem.with_suffix(".png"),spec["subjects"])
    result = dict(baseline=dict(wall_speck_pixels=base_wall,layer_speck_pixels=base_parts,
                                iou=metrics(old,targets).tolist(),**{k:v for k,v in quality(old,targets).items() if k!="iou"}),
                  options=[v[0] for v in options])
    (out/"smoothness.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--sweeps",type=int,default=10)
    args = parser.parse_args()
    run(args.model,args.out,args.sweeps)
