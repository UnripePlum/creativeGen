"""Refit Reef as three seascapes so horizontal water can support more cubical mass."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from carve_tides import compare as carve
from connected_cover import run as connect
from readable_reef import align_targets, filled_path, masks
from reef_cubelike import photos
from reef_opening import CAMERAS, arrangements, cube_maps
from search import lattice


def scene_masks(n,deep):
    y,x=np.indices((n,n),dtype=float)
    base=masks(n)
    fields=[]
    for index,mask in enumerate(base):
        yy,xx=np.nonzero(mask)
        box=((5,1,63,54),(1,7,67,57),(3,4,67,53))[index]
        left,top,right,bottom=box
        u=xx.min()+(xx.max()-xx.min())*(x-left)/(right-left)
        v=yy.min()+(yy.max()-yy.min())*(y-top)/(bottom-top)
        body=ndimage.map_coordinates(mask.astype(float),(v,u),order=1,mode='constant')>=.5
        # Keep the waterline optically useful in all three scenes while letting the
        # whale remain a visibly separate shape in the air above it.
        horizon = filled_path(n,(0,57-index),[
            ((12,54),(21,56),(33,55-index)),
            ((44,51),(55,54),(67,52+index)),
            ((68,56),),((67,60+deep),),
            ((53,63+deep),(33,58+deep),(19,64+deep)),
            ((9,62+deep),(3,65+deep),(0,61+deep)),
            ((0,57-index),)])
        fields.append(body|horizon)
    return np.stack(fields)


def run(model,camera,out,style,short):
    meta=json.loads(model.with_suffix('.json').read_bytes())
    n=meta['n']
    if n!=69:
        raise ValueError('The study uses the existing 69-grid Reef design.')
    with np.load(model) as saved:
        original=saved['points']
    if short:
        meta.update(moves=[[2,0,1],[0,1,1],[0,0,-1]],checkpoints=[0,1,3])
    out.mkdir(parents=True,exist_ok=True)
    source=out/'input.npz'
    np.savez_compressed(source,points=original,targets=scene_masks(n,style))
    source.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    align_targets(source,out,26)
    connect(out/'cover-0.npz',out/'cover',False,20)
    carve(out/'cover/branched-2.npz',out/'carved')
    world=lattice(n)
    size,rays,target=cube_maps(n,world)
    entries=[]
    findings=[]
    for kind,asset in (('branched',out/'cover/branched-1.npz'),('carved',out/'carved/ridge.npz')):
        with np.load(asset) as saved:
            shape=saved['points']
        ranked=arrangements(shape,n,size,rays,target,3)
        value,opening,_,view=ranked[0]
        entries.append((kind,asset,opening,CAMERAS[view]))
        findings.append(dict(name=kind,opening_iou=value,turns=opening,view=CAMERAS[view]))
    photos(model,camera,out,entries)
    (out/'opening-choice.json').write_text(json.dumps(findings,indent=2),encoding='utf-8')
    print(findings,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','camera','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--deep',type=int,default=1)
    parser.add_argument('--short',action='store_true')
    a=parser.parse_args()
    run(a.model,a.camera,a.out,a.deep,a.short)

