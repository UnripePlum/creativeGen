"""Compare small coupled layer turns on the actual Reef mesh."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from adaptive_motion import TILT, cast, secondary_fraction
from cinematic_take import ease
from reef_gestures import SUBJECTS, panel
from render import load_model, transform
from search import layer_mask, rotate


def regions(mask,subject):
    yy,xx=np.nonzero(mask)
    y,x=np.indices(mask.shape)
    u=(x-xx.min())/(xx.max()-xx.min())
    v=(y-yy.min())/(yy.max()-yy.min())
    if subject=='boat':
        parts=(v<.52,(v>=.52)&(v<.78),v>=.78)
    elif subject=='wave':
        parts=(v<.51,(v>=.51)&(v<.74),v>=.74)
    else:
        parts=(u<.37,(u>=.37)&(u<.63),u>=.63)
    return parts


def movement(reference,mask,parts):
    base=reference|mask
    delta=reference^mask
    movement=[float(np.count_nonzero(delta&p)/max(1,np.count_nonzero(base&p))) for p in parts]
    return dict(match=float(1-delta.sum()/max(1,base.sum())),regions=movement,
                detached=float(secondary_fraction(mask)))


def score(near,far):
    travel=np.array(far['regions'])
    benefit=.77*travel.min()+.23*np.median(travel)
    return float(benefit-1.3*far['detached']-.85*max(0,.75-far['match'])
                 -.42*max(0,.85-near['match']))


def cast_slabs(scene,mesh,normals,axis,parts,degrees,fixed):
    pos,normal=mesh,normals
    for subset,angle in zip(parts,degrees):
        if angle:
            pos,normal=transform(pos,normal,subset,axis,float(np.deg2rad(angle)))
    return cast(scene,pos,np.logical_or.reduce(parts),axis,1,0,fixed)[::3,::3].copy()


def study(model,camera,out):
    spec,scene,slots,_,_=load_model(model,.055,(360,202),1,.62,'gallery',signed=True,tilt=TILT,
                                     protect_thin=True,framing=camera)
    n=spec['n']
    mesh,directions=scene.faces,scene.normal
    out.mkdir(parents=True,exist_ok=True)
    report={}
    montage=[]
    for j in range(len(spec['moves'])+1):
        if j in spec['checkpoints']:
            subject=SUBJECTS[spec['checkpoints'].index(j)]
            trials=[]
            for axis in range(3):
                for left,right in combinations((-1,0,1),2):
                    parts=[layer_mask(slots,n,axis,z) for z in (left,right)]
                    if not all(part.any() for part in parts):
                        continue
                    fixed=scene.fixed_piece_buffers(mesh,np.logical_or.reduce(parts))
                    reference=cast_slabs(scene,mesh,directions,axis,parts,(0,0),fixed)
                    zones=regions(reference,subject)
                    for pattern in ((10,16),(16,10),(12,-12)):
                        for sign in (-1,1):
                            angles=np.asarray(pattern)*sign if axis==1 else np.asarray(pattern)*(.71*sign)
                            half=cast_slabs(scene,mesh,directions,axis,parts,angles/2,fixed)
                            peak=cast_slabs(scene,mesh,directions,axis,parts,angles,fixed)
                            near,far=movement(reference,half,zones),movement(reference,peak,zones)
                            trials.append((score(near,far),axis,(left,right),angles,near,far))
            trials.sort(key=lambda row:row[0],reverse=True)
            stage=[]
            for value,axis,layers,angles,near,far in trials[:7]:
                fixed_sub=[layer_mask(slots,n,axis,z) for z in layers]
                fixed=scene.fixed_piece_buffers(mesh,np.logical_or.reduce(fixed_sub))
                pictures=[cast_slabs(scene,mesh,directions,axis,fixed_sub,angles*f,fixed)
                          for f in (0,.23,.52,.76,1.)]
                least=min(movement(pictures[0],image,regions(pictures[0],subject))['match'] for image in pictures)
                stage.append(dict(score=value,axis=axis,layers=layers,angles=angles.tolist(),
                                  halfway=near,peak=far,min_match=least))
                label=f"{subject}: {'XYZ'[axis]} {layers[0]:+}/{layers[1]:+}  {angles[0]:+.0f}/{angles[1]:+.0f} degrees"
                montage.append((label,pictures))
            panel(montage[-len(stage):],out/f'{subject}.jpg')
            report[subject]=stage
            (out/'joint-turns.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(subject,stage[:2],flush=True)
        if j==len(spec['moves']):
            break
        axis,layer,sign=spec['moves'][j]
        selected=layer_mask(slots,n,axis,layer)
        mesh,directions=transform(mesh,directions,selected,axis,sign*np.pi/2)
        slots[selected]=np.rint(rotate(slots[selected],axis,sign*np.pi/2)).astype(slots.dtype)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('camera',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    study(a.model,a.camera,a.out)

