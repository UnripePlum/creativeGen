"""Build an offline pose-by-pose tour of a mixed-axis sculpture."""

import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cinematic_take import keys,place
from closed_reef import TILT,snapshots
from render import load_model
from shape_diversity import normalize


def uri(image,size=None):
    memory=BytesIO()
    if size is not None:
        image=image.resize(size,Image.Resampling.LANCZOS)
    image.save(memory,format='WEBP',quality=87,method=5)
    return 'data:image/webp;base64,'+base64.b64encode(memory.getvalue()).decode('ascii')


def render(model, camera, record, out):
    audit=json.loads(record.read_bytes())
    high=audit['selected']
    route=high['turns']
    if len(route)!=64:
        raise ValueError('The atlas expects 64 turns with the last pose repeated.')
    _,scene,slots,_,_=load_model(model,.055,(896,504),1,.62,'gallery',signed=True,
                                 tilt=TILT,protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.48)
    room=keys(json.loads(camera.read_bytes()))
    room[4]*=1.13
    scene.environment='patina'
    scene.prepare_satin()
    place(scene,room)
    cues=[]
    poses=[]
    for i,(form,norm,_) in enumerate(snapshots(scene,slots.copy(),route)):
        photo=scene.render(form,norm)
        opaque=scene.shadow.copy()
        cast=sha256(opaque.tobytes()).hexdigest()
        if i==64:
            if cast!=poses[0]['shadow_hash'] or uri(photo)!=poses[0]['scene']:
                raise RuntimeError('The tour does not return to the same rendered figure.')
            break
        if scene.projection_in_camera()<1. or scene.occluded_wall_fraction>1e-5:
            raise RuntimeError(f'Tour pose {i+1} does not show the complete wall shadow.')
        mini=normalize(opaque,150)
        tile=np.where(mini[...,None],np.array([41,55,57],dtype=np.uint8),np.array([233,224,198],dtype=np.uint8))
        thumb=uri(Image.fromarray(tile), (112,112))
        poses.append(dict(scene=uri(photo),shadow=thumb,shadow_hash=cast))
        axis,slab,sign=route[i]
        cues.append(dict(axis='XYZ'[axis],layer=slab,direction=90*sign,
                         changed=round(100*audit['per_turn_shadow_change'][i],1)))
        if i%16==15:
            print('Tour stills',i+1,flush=True)
    distinct=len({item['shadow_hash'] for item in poses})
    if distinct!=64:
        raise RuntimeError(f'Tour only includes {distinct} distinct shadows.')
    frame=dict(poses=poses,turns=cues,sizing=[896,504],first_last_identical=True)
    template=Path(__file__).with_name('mixed-tour.html').read_text(encoding='utf-8')
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(template.replace('__TOUR_DATA__',json.dumps(frame,separators=(',',':'))),encoding='utf-8')
    print(dict(shadows=distinct,bytes=out.stat().st_size,closed=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sculpture',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('poses',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    render(a.sculpture,a.camera,a.poses,a.out)
