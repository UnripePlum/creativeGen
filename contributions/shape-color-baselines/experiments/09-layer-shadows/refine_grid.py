"""Reconstruct SDXL targets at a denser sampling grid while preserving the turn program."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from search import OUT, depth_audit, metrics, poses, project
from sequence_search import normalize, shifted


def resize_model(base,out,n):
    meta=json.loads(base.with_suffix(".json").read_bytes())
    old_n=meta["n"]
    with np.load(base) as data:
        basis=data["points"].copy()
    source=[OUT/path for path in meta["source_paths"]]
    masks=[]
    shifts=meta["offsets"]
    for path,fit,shift in zip(source,meta["fits"],shifts):
        raw=normalize(path,n,fit)
        placed=shifted(raw,*np.rint(np.array(shift)*n/old_n).astype(int))
        masks.append(placed)
    volume=np.zeros((old_n,)*3,dtype=np.uint8)
    volume[tuple((basis+old_n//2).T)]=1
    resized=ndimage.zoom(volume,n/old_n,order=0,grid_mode=True,mode="grid-constant")
    points=np.argwhere(resized).astype(np.int16)-n//2
    targets=np.stack(masks)
    motion=poses(points,n,meta["moves"])
    shadows=np.stack([project(motion[i],n) for i in meta["checkpoints"]])
    states,audit=depth_audit(points,n)
    meta.update(n=n,iou=metrics(shadows,targets).tolist(),depth_states=audit,source_resolution=old_n)
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,points=points,targets=targets,shadows=shadows,depth_shadows=states)
    out.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(n,"starting fit",meta["iou"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--grid",type=int,default=87)
    args=parser.parse_args()
    resize_model(args.base,args.out,args.grid)
