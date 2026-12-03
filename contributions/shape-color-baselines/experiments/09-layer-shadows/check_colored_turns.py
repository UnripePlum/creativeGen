"""Measure sampled colored wall light from the actual rendered meshes at all stops."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from render import load_model,transform
from search import layer_mask


def verify(model,pigments,out):
    frame_size=(640,360)
    _,scene,tags,_,_ = load_model(model,.095,frame_size,1,.78,'gallery',signed=True,penumbra=.29,tilt=(.65,.55),
                                 pigments=pigments,protect_thin=True,soft_normals=True,colored_shadow=True)
    scene.environment='indigo'
    scene.prepare_canvas()
    scene.prepare_satin()
    states = list(product(range(4),repeat=3))
    frames=[]
    optics=[]
    black=[]
    for i,pose in enumerate(states):
        bodies,normals=scene.faces,scene.normal
        for layer,angle in enumerate(pose):
            if angle:
                bodies,normals=transform(bodies,normals,layer_mask(tags,scene.n,1,layer-1),1,angle*np.pi/2)
        frames.append(scene.render(bodies,normals))
        optics.append(scene.wall_color_transfer.copy())
        black.append(scene.wall_mask())
        if (i+1)%16==0:
            print('Rendered color states:',i+1,flush=True)
    lens=np.stack(optics)
    shapes=np.stack(black)
    measurements=[]
    for i,current in enumerate(states):
        for layer in range(3):
            destination=list(current)
            destination[layer]=(current[layer]+1)%4
            j=states.index(tuple(destination))
            contrast=np.abs(lens[i]-lens[j]).max(axis=2)
            changed=[int((contrast>=cut).sum()) for cut in (.05,.075,.10)]
            measurements.append(dict(start=i,end=j,layer=layer,changed_samples=changed,
                                     gray_changes=int((shapes[i]^shapes[j]).sum())))
    rows=sorted((row for row in measurements if row['layer']==2),key=lambda value:value['gray_changes'])[:5]
    sheet=Image.new('RGB',(1140,270*len(rows)+12),'#161f2b')
    notes=ImageDraw.Draw(sheet)
    for i,row in enumerate(rows):
        ypos=i*270
        notes.text((10,ypos+13),f"Rear {row['start']:02d} to {row['end']:02d}",fill='#f0d8ad')
        notes.text((10,ypos+41),f"Dark mask: {row['gray_changes']} px",fill='#e0e5e7')
        notes.text((10,ypos+58),f"Color delta: {row['changed_samples'][1]} px",fill='#e0e5e7')
        for j,pose in enumerate((row['start'],row['end'])):
            sheet.paste(frames[pose].resize((452,254),Image.Resampling.LANCZOS),(199+j*465,ypos))
    out.mkdir(parents=True,exist_ok=True)
    sheet.save(out/'quiet-rear.jpg',quality=92)
    np.savez_compressed(out/'physical-transmission.npz',optical_rgb=lens,black_ray_geometry=shapes,angles=np.asarray(states))
    result=dict(physical_wall_rgb=True,thresholds=[.05,.075,.10],
                weakest_for_layer=[np.stack([row['changed_samples'] for row in measurements if row['layer']==part]).min(axis=0).tolist()
                                    for part in range(3)],weakest_rear_gray_comparison=rows,all_edges=measurements)
    (out/'color-wall-audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='all_edges'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('pigments',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    verify(a.model,a.pigments,a.out)
