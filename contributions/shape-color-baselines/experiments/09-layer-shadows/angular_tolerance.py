"""Measure how errors in the three quarter-turn stops change the projected silhouettes."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from current_study import STATES,TILT
from currents_lamp import rescale
from front_mount import cast
from rear_fan import topology
from render import Scene,load_model
from search import layer_mask,rotate


def screen(room,cast_parts,increment=0.):
    field=[]
    for part in cast_parts:
        masks=[]
        for quarter in range(4):
            tilt=np.deg2rad(90*quarter+increment)
            geometry=rotate(part.reshape(-1,3),1,tilt).reshape(-1,4,3)
            masks.append(cast(room,geometry))
        field.append(np.stack(masks))
    return field


def report(model,camera,out):
    info,stage,slabs,_,_=load_model(model,.082,(540,304),1,.62,'gallery',solid_slabs=True,
                                  tilt=TILT,protect_thin=True,soft_normals=True,framing=camera)
    body,norm=rescale(stage.faces,stage.normal,3.25*stage.n)
    room=Scene(stage.n,body,norm,stage.color,(300,168),1,'gallery',tilt=TILT,point_distance=3.25)
    room.wall=1.63*room.n
    parts=[body[layer_mask(slabs,room.n,1,key)] for key in (-1,0,1)]
    nominal=screen(room,parts)
    clean=[np.logical_or.reduce([layer[q] for layer,q in zip(nominal,pose)]) for pose in STATES]
    clean_packed=np.packbits(np.stack(clean).reshape(64,-1),axis=1)
    table=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    notes=info['rear_fan']
    highlighted=[STATES.tolist().index(notes[key]) for key in ('rear_before','rear_after')]
    original_openings=[topology(clean[i])[0] for i in highlighted]
    examples=Image.new('RGB',(1056,268),'#17252c')
    labels=ImageDraw.Draw(examples)
    for degrees in (.50,1.,2.,4.):
        levels=[screen(room,parts,-degrees),screen(room,parts,degrees)]
        sets=np.asarray(levels)
        packed=np.packbits(sets.reshape(2,3,4,-1),axis=-1)
        all_scores=[]
        single_layer=[]
        for active in range(3):
            scores=[]
            remainder=np.logical_or.reduce([nominal[i][STATES[:,i]] for i in range(3) if i!=active])
            still=np.packbits(remainder.reshape(64,-1),axis=-1)
            for q in range(2):
                moved=packed[q,active,STATES[:,active]]|still
                overlap=table[clean_packed&moved].sum(1)/table[clean_packed|moved].sum(1).clip(1)
                scores.extend(overlap.tolist())
            single_layer.append(float(min(scores)))
        ranges=[]
        first_pair=None
        for signs in product((0,1),repeat=3):
            received=np.bitwise_or.reduce([packed[q,k,STATES[:,k]] for k,q in enumerate(signs)])
            values=table[received&clean_packed].sum(1)/table[received|clean_packed].sum(1).clip(1)
            all_scores.extend(values.tolist())
            endpoints=[]
            pair=[]
            for i in highlighted:
                actual=np.logical_or.reduce([sets[q,k,STATES[i,k]] for k,q in enumerate(signs)])
                endpoints.append(topology(actual)[0])
                pair.append(actual)
            ranges.append(endpoints)
            if first_pair is None:
                first_pair=pair
        regions=np.asarray(ranges)
        entry=dict(stop_error_degrees=degrees,one_layer_minimum_iou=single_layer,
                   simultaneous_minimum_iou=float(min(all_scores)),
                   simultaneous_p05_iou=float(np.quantile(all_scores,.05)),
                   simultaneous_mean_iou=float(np.mean(all_scores)),
                   opening_before_range=[float(regions[:,0].min()),float(regions[:,0].max())],
                   opening_after_range=[float(regions[:,1].min()),float(regions[:,1].max())])
        rows.append(entry)
        print(entry,flush=True)
        x=int((len(rows)-1)*264)
        labels.text((x+6,7),f'±{degrees:g}° per layer',fill='#f3e7c7')
        for k,img in enumerate(first_pair):
            crop=Image.fromarray(np.uint8(232-189*img))
            yy,xx=np.nonzero(clean[highlighted[k]]|img)
            silhouette=crop.crop((xx.min()-6,yy.min()-6,xx.max()+7,yy.max()+7))
            silhouette.thumbnail((123,228))
            examples.paste(silhouette,(x+k*128+6,28))
    examples.save(out/'stop-angles.jpg',quality=94)
    payload=dict(optics='calibrated point source, central ray',wall_sample_grid=[room.light_size]*2,
                 held_poses=64,error_sign_corners_per_pose=8,nominal_opening_fractions=original_openings,
                 results=rows)
    (out/'stop-tolerance.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    report(a.model,a.camera,a.out)
