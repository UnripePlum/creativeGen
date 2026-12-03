"""Add supports inside a multi-pose visual hull without changing the selected wall masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from refine_parts import label_parts
from search import depth_audit, lattice, pixel_ids, poses, project


def reinforce(path,out,radii):
    info=json.loads(path.with_suffix(".json").read_bytes())
    n=info["n"]
    with np.load(path) as data:
        initial,targets,shadows=(data[k].copy() for k in ("points","targets","shadows"))
    flat=lattice(n)
    route=poses(flat,n,info["moves"])
    maps=np.stack([pixel_ids(route[i],n) for i in info["checkpoints"]])
    allowed=np.take_along_axis(shadows.reshape(len(shadows),-1),maps,axis=1).all(axis=0).reshape((n,)*3)
    current=np.zeros_like(allowed)
    current[tuple((initial+n//2).T)]=True
    assert np.all(allowed[current])
    slot=n//3
    kernel=ndimage.generate_binary_structure(3,1)
    out.mkdir(parents=True,exist_ok=True)
    for radius in radii:
        augmented=current.copy()
        for i in range(0,n,slot):
            for j in range(0,n,slot):
                for k in range(0,n,slot):
                    s=(slice(i,i+slot),slice(j,j+slot),slice(k,k+slot))
                    old,can_fill=current[s],allowed[s]
                    if np.any(old) and radius:
                        augmented[s]=ndimage.binary_dilation(old,kernel,iterations=radius,mask=can_fill)
        assigned=flat[augmented.ravel()]
        final=poses(assigned,n,info["moves"])
        actual=np.stack([project(final[i],n) for i in info["checkpoints"]])
        np.testing.assert_array_equal(actual,shadows)
        states,count=depth_audit(assigned,n)
        output=out/f"growth-{radius}"
        components=label_parts(assigned,n)
        source=dict(**info)
        source.update(voxels=len(assigned),components=len(components),growth_radius=radius,depth_states=count)
        output.with_suffix(".json").write_text(json.dumps(source,indent=2),encoding="utf-8")
        np.savez_compressed(output.with_suffix(".npz"),points=assigned,targets=targets,shadows=actual,depth_shadows=states)
        print(radius,"voxels",len(assigned),"components",len(components),"states",count["unique"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--radii",nargs="+",type=int,default=[0,1,2,3,6,10])
    args=parser.parse_args()
    reinforce(args.model,args.out,args.radii)
