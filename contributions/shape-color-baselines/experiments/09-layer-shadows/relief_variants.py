"""Shape lens-like relief along the light axis without altering any depth-state mask."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from detail_orbits import list_layers
from refine_parts import label_parts
from search import depth_audit, poses, project


def carve(masks,n,amplitude,falloff):
    z,y,x = np.indices((n,n,n))-n//2
    width = n//3
    volume = np.zeros((n,n,n),dtype=bool)
    for k,mask in enumerate(masks):
        distance = ndimage.distance_transform_edt(mask)
        chunk = ((y+n//2)//width)==k
        bottom = (k-1)*width
        # The phase changes along the continuous relief. The taper keeps short
        # details narrow in depth as well as thin in the front projection.
        ux = x[:,0,:]/n
        uz = -z[:,0,:]/n
        curvature = np.sin(ux*8.1+uz*2.8+k)*np.cos(uz*7.7+ux*4.5+k*.8)
        lifted = np.rint(amplitude*width*curvature + width*.12*(ux-uz)).astype(np.int16)
        radius = np.minimum(width*.46, width*(.035+.30*(1-np.exp(-distance/falloff))))
        radius = np.rint(radius).astype(np.int16)
        gauge = (np.abs(y-bottom-lifted[:,None,:])<=radius[:,None,:])
        volume |= chunk & gauge & mask[:,None,:]
    return np.stack((x[volume],y[volume],-z[volume]),axis=-1).astype(np.int16)


def compare(model,out):
    spec = json.loads(model.with_suffix(".json").read_bytes())
    n = spec["n"]
    with np.load(model) as data:
        before,targets,shadows = data["points"],data["targets"],data["shadows"]
    masks = list_layers(before,n)
    expected,statistics = depth_audit(before,n)
    out.mkdir(parents=True,exist_ok=True)
    print("reference",len(before),"voxels",len(label_parts(before,n)),"components",flush=True)
    for name,amplitude,falloff in (("shallow",.10,4.2),("arched",.30,2.6),("curl",.41,1.8)):
        sculpture = carve(masks,n,amplitude,falloff)
        verified,actual = depth_audit(sculpture,n)
        np.testing.assert_array_equal(expected,verified)
        assert actual==statistics
        travel = poses(sculpture,n,spec["moves"])
        seen = np.stack([project(travel[i],n) for i in spec["checkpoints"]])
        np.testing.assert_array_equal(shadows,seen)
        record = dict(spec)
        record.update(depth_states=actual,volume_variation=name,voxels=len(sculpture),
                      components=len(label_parts(sculpture,n)), amplitude=amplitude,falloff=falloff)
        stem = out/name
        stem.with_suffix(".json").write_text(json.dumps(record,indent=2),encoding="utf-8")
        np.savez_compressed(stem,points=sculpture,targets=targets,shadows=seen,depth_shadows=verified)
        print(name,record["voxels"],"voxels",record["components"],"components",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    compare(args.model,args.out)
