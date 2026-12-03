"""Locate the rigid geometry responsible for an isolated wall fragment."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from adaptive_motion import TILT
from render import e04,load_model,transform
from search import layer_mask,rotate


def analyze(shape,camera,out):
    config,stage,tags,_,_=load_model(shape,.055,(480,270),1,.62,'gallery',signed=True,tilt=TILT,
                                     protect_thin=True,soft_normals=True,framing=camera)
    mesh,normals=stage.faces,stage.normal
    groups=tags.copy()

    def cast(body):
        source=stage.light_coordinates(body.reshape(-1,3))
        depth,index=e04.rasterize(source,stage.tri,stage.light_size,stage.light_size)
        return depth<stage.wall,index//2

    out.mkdir(parents=True,exist_ok=True)
    sheet=Image.new('RGB',(1210,229*4),'#15242b')
    draw=ImageDraw.Draw(sheet)
    gold=np.array([224,160,90],dtype=np.uint8)
    edge=np.array([140,184,173],dtype=np.uint8)
    dials=(.10,.31,.54,.76,.95)
    candidates=[]
    by_sixth=[]
    old=None
    for j,(axis,layer,sign) in enumerate(config['moves']):
        parts=layer_mask(groups,stage.n,axis,layer)
        if j==3:
            old,_=cast(mesh)
        if j>=3:
            for k,value in enumerate(dials):
                body,_=transform(mesh,normals,parts,axis,sign*value*np.pi/2)
                current,top=cast(body)
                neighbors=ndimage.binary_dilation(old,iterations=8)
                incident=current&~neighbors
                colors=np.full((*current.shape,3),[238,224,190],dtype=np.uint8)
                colors[old]=edge
                colors[current]=[37,46,47]
                colors[incident]=gold
                space=Image.fromarray(colors)
                active=old|current
                yy,xx=np.nonzero(active)
                crop=space.crop((xx.min()-18,yy.min()-18,xx.max()+19,yy.max()+19))
                crop.thumbnail((228,201),Image.Resampling.LANCZOS)
                x,y=242*k,229*(j-3)
                sheet.paste(crop,(x+(242-crop.width)//2,y+24))
                draw.text((x+13,y+7),f'Turn {j+1} at {value*90:.0f}°',fill='#eee3c8')
                labels,n=ndimage.label(incident,np.ones((3,3),dtype=bool))
                stats=np.bincount(labels.ravel(),minlength=n+1)
                stats[0]=0
                for identifier in np.argsort(stats)[-4:][::-1]:
                    if stats[identifier]<50:
                        continue
                    mark=labels==identifier
                    yy,xx=np.nonzero(mark)
                    span=(xx.max()-xx.min()+1)*(yy.max()-yy.min()+1)
                    contour=stats[identifier]/span
                    if contour<.46:
                        continue
                    cube,count=np.unique(groups[top[mark]],axis=0,return_counts=True)
                    ordered=np.argsort(count)[::-1]
                    base,count_base=np.unique(tags[top[mark]],axis=0,return_counts=True)
                    ranking=np.argsort(count_base)[::-1]
                    best=dict(after_turns=j,angle_fraction=value,pixels=int(stats[identifier]),
                              rectangle_fill=float(contour),bounds_light_buffer=[int(xx.min()),int(yy.min()),
                                                                                 int(xx.max()),int(yy.max())],
                              occupied_slots=cube[ordered].tolist(),slot_ray_counts=count[ordered].tolist(),
                              initial_slots=base[ranking].tolist(),initial_slot_ray_counts=count_base[ranking].tolist())
                    candidates.append((stats[identifier]*contour,best,mark))
                    if j==5 and value==.54:
                        by_sixth.append((stats[identifier]*contour,best,mark))
        mesh,normals=transform(mesh,normals,parts,axis,sign*np.pi/2)
        groups[parts]=np.rint(rotate(groups[parts],axis,sign*np.pi/2)).astype(groups.dtype)
    if not candidates:
        raise RuntimeError('No large concentrated shadow fragment was detected.')
    ranked=sorted(candidates,key=lambda row:row[0],reverse=True)
    named=ranked[0][1]
    image=ranked[0][2]
    (out/'fragment-analysis.json').write_text(json.dumps(dict(selected=named,comparisons=[a[1] for a in ranked[:16]],
                                light_grid_step=stage.light_step,light_grid_origin=stage.light_origin,
                                wall_light_buffer=[stage.light_size]*2),indent=2),encoding='utf-8')
    np.save(out/'selected-fragment.npy',image)
    if by_sixth:
        _,detail,query=max(by_sixth,key=lambda row:row[0])
        np.save(out/'sixth-turn-fragment.npy',query)
        (out/'sixth-turn-fragment.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
    sheet.save(out/'new-rays-by-angle.jpg',quality=94)
    print(named,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    analyze(a.model,a.camera,a.out)
