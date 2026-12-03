"""Prove that the same material, arranged by layer turns, makes the joint shadow."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from search import layer_mask, move, poses, project


def audit(model,out):
    descriptor=json.loads(model.with_suffix(".json").read_bytes())
    n=descriptor["n"]
    with np.load(model) as data:
        points=data["points"].copy()
        expected=data["shadows"].copy()
    moves=descriptor["moves"]
    frames=poses(points,n,moves)
    for i,(axis,layer,sign) in enumerate(moves):
        before,after=frames[i:i+2]
        moving=layer_mask(before,n,axis,layer)
        assert np.array_equal(before[~moving],after[~moving])
        assert np.array_equal(before[:,axis],after[:,axis])
        assert np.unique(after,axis=0).shape==after.shape
        assert np.array_equal(move(after,n,(axis,layer,-sign)),before)
    checks=[project(frames[s],n) for s in descriptor["checkpoints"]]
    np.testing.assert_array_equal(checks,expected)

    variants=[]
    near_names=("Light-side layer","Middle layer","Wall-side layer","All layers")
    images=[]
    for i,angles in enumerate(product(range(4),repeat=3)):
        points_in_pose=points
        parts=[]
        for layer,times in zip((-1,0,1),angles):
            for _ in range(times):
                points_in_pose=move(points_in_pose,n,(1,layer,1))
            parts.append(project(points_in_pose[layer_mask(points_in_pose,n,1,layer)],n))
        full=project(points_in_pose,n)
        np.testing.assert_array_equal(full,np.logical_or.reduce(parts))
        private=[int(np.count_nonzero(m & ~np.logical_or.reduce([p for j,p in enumerate(parts) if j!=k])))
                 for k,m in enumerate(parts)]
        variants.append(dict(depth_turns=angles,unique_pixels_added_by_layer=private,
                             final_shadow_area=int(full.sum())))
        images.append([*parts,full])
    all_frames=np.stack([a[-1] for a in images])
    edges=[]
    for ix,angles in enumerate(product(range(4),repeat=3)):
        a=all_frames[ix]
        for i in range(3):
            target_index=ix+(1 if angles[i]<3 else -3)*4**(2-i)
            b=all_frames[target_index]
            edges.append((i,int(np.count_nonzero(a ^ b)),
                          float(np.count_nonzero(a ^ b)/np.count_nonzero(a | b))))
    summary=dict(moves=len(moves),snapshots=len(checks),all_depth_states=len(images),
                 distinct_depth_states=len({a.tobytes() for a in all_frames}),
                 all_three_layers_add_visible_pixels_in=sum(min(v["unique_pixels_added_by_layer"])>0 for v in variants),
                 tested_single_turns=len(edges),
                 changed_single_turns=sum(edge[1]>0 for edge in edges),
                 min_difference_by_layer=[min(row[1] for row in edges if row[0]==i) for i in range(3)],
                 median_difference_by_layer=[float(np.median([row[2] for row in edges if row[0]==i])) for i in range(3)],
                 states=variants)
    out.mkdir(parents=True,exist_ok=True)
    (out/"motion-and-contributions.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    board=Image.new("RGB",(4*221+32,3*177+74),"#1a2225")
    draw=ImageDraw.Draw(board)
    for j,name in enumerate(near_names):
        draw.text((22+221*j,15),name,fill="#f2dbb8")
    for i,(index,label) in enumerate(((0,"Starting pose"),(16,"Front +90"),(17,"Rear +90 after front turn"))):
        for j,mask in enumerate(images[index]):
            box=(22+221*j,51+177*i)
            art=Image.fromarray(np.where(mask,38,226).astype(np.uint8))
            art=art.resize((164,164),Image.Resampling.NEAREST).convert("RGB")
            board.paste(art,box)
        draw.text((26,213+i*177),label,fill="#e3d1ae",stroke_width=2,stroke_fill="#1a2225")
    board.save(out/"layer-contributions.png")
    print(json.dumps({k:v for k,v in summary.items() if k!="states"}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    audit(args.model,args.out)
