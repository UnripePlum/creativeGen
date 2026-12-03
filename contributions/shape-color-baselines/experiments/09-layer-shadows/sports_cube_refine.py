"""Strengthen the existing sports pieces in rays already dark or outside the lamp."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage

from adaptive_motion import TILT
from cinematic_take import keys,place,rigid_frame
from reef_cut_cube import projected
from render import e04,load_model,transform
from search import lattice,layer_mask,poses,rotate


def move_mesh(mesh,normal,tags,n,action):
    axis,level,sign=action
    part=layer_mask(tags,n,axis,level)
    faces,direction=transform(mesh,normal,part,axis,sign*np.pi/2)
    tags[part]=np.rint(rotate(tags[part],axis,sign*np.pi/2)).astype(tags.dtype)
    return faces,direction


def enlarge(source,camera,plan,out):
    spec,scene,tags,_,_=load_model(source,.10,(560,360),1,.76,'gallery',signed=True,
                                tilt=TILT,protect_thin=True,framing=camera)
    n=scene.n
    meta=json.loads(plan.read_bytes())
    opening_rigid=np.asarray(meta['opening_rigid'])
    with np.load(source) as file:
        existing=file['points']
        contents={name:file[name] for name in ('targets','opening_target')}
    reference=np.concatenate((~contents['opening_target'][None],~contents['targets']))
    grid=np.indices((n,n))-n//2
    boundary=float(np.hypot(*grid)[reference.any(axis=0)].max()/n)
    inner=round(boundary+.015,3)
    outer=round(inner+.065,3)
    lamp=(inner,outer)
    world=lattice(n)
    path=poses(world,n,spec['moves'])
    keep=np.ones(len(world),dtype=bool)
    body,normals=scene.faces,scene.normal
    for i in range(len(spec['moves'])+1):
        if i==0 or i in spec['checkpoints']:
            posed,_,_=rigid_frame(body,normals,None,opening_rigid,n) if i==0 else (body,normals,None)
            slots,_,_=rigid_frame(path[i],None,None,opening_rigid,n) if i==0 else (path[i],None,None)
            coords=scene.light_coordinates(posed.reshape(-1,3))
            z,_=e04.rasterize(coords,scene.tri,*((scene.light_size,)*2))
            distance=ndimage.distance_transform_edt(z<scene.wall)
            candidate=scene.light_coordinates(slots)[:,:2]
            eligible=ndimage.map_coordinates(distance,candidate[:,::-1].T,order=1,mode='constant')>=scene.light_step*.88
            x,y=scene.light_plane(*slots[:,[0,2,1]].T)
            outside=np.hypot(x,y)>outer*n+1.0
            keep &= eligible|outside
        if i<len(spec['moves']):
            body,normals=move_mesh(body,normals,tags,n,spec['moves'][i])

    seed=np.zeros((n,n,n),dtype=bool)
    seed[tuple((existing+n//2).T)]=True
    permitted=keep.reshape((n,)*3)|seed
    grown=seed.copy()
    size=n//3
    for x,y,z in product(range(0,n,size),repeat=3):
        cell=np.s_[x:x+size,y:y+size,z:z+size]
        grown[cell]=ndimage.binary_propagation(seed[cell],mask=permitted[cell])
    points=np.column_stack(np.nonzero(grown)).astype(np.int16)-n//2
    motion=poses(points,n,spec['moves'])
    destination=out/'cut-cube.npz'
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination,points=points,shadows=np.stack([projected(motion[i],n) for i in spec['checkpoints']]),
                        **contents)
    destination.with_suffix('.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    meta.update(fixed_light_disk=lamp,muted_body=True)
    (out/'plan.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    framing=json.loads(camera.read_bytes())
    framing.update(azimuth=-34,elevation=15,center_x_widths=.62,wall_widths=2.25,center_z_widths=.08)
    camera_out=out/'frame.json'
    camera_out.write_text(json.dumps(framing,indent=2),encoding='utf-8')
    return destination,camera_out,opening_rigid,lamp,len(existing),len(points)


def preview(model,camera,opening_rigid,lamp,out):
    spec,scene,tags,_,targets=load_model(model,.10,(560,360),1,.76,'gallery',signed=True,
        penumbra=.20,tilt=TILT,protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.45)
    scene.environment='patina'
    scene.muted_body=True
    scene.key_disk=lamp
    scene.prepare_satin()
    place(scene,keys(json.loads(camera.read_bytes())))
    with np.load(model) as saved:
        expected=np.concatenate((~saved['opening_target'][None],~targets))
    boards=Image.new('RGB',(1120,768),'#142126')
    words=ImageDraw.Draw(boards)
    font=ImageFont.truetype('segoeui.ttf',19)
    body,normals=scene.faces,scene.normal
    names=('Question mark','Soccer ball','Baseball bat','Basketball')
    scores=[]
    for i in range(len(spec['moves'])+1):
        key=(0,*spec['checkpoints'])
        if i in key:
            posed,direction,_=rigid_frame(body,normals,None,opening_rigid,scene.n) if i==0 else (body,normals,None)
            image=scene.render(posed,direction)
            index=key.index(i)
            x,y=index%2*560,index//2*384
            boards.paste(image,(x,y+24))
            words.text((x+15,y+1),names[index],font=font,fill='#efe4cd')
            image.save(out/f'{index}-figure.png')
            grid=np.indices((scene.n,scene.n))-scene.n//2
            within=np.hypot(*grid)<scene.n*lamp[1]
            light=~scene.wall_mask()
            goal=expected[index]
            scores.append(float((light&goal&within).sum()/((light|goal)&within).sum()))
        if i<len(spec['moves']):
            body,normals=move_mesh(body,normals,tags,scene.n,spec['moves'][i])
    boards.save(out/'opening-and-figures.jpg',quality=95)
    return scores


def run(source,camera,plan,out):
    model,frame,opening,lamp,before,after=enlarge(source,camera,plan,out)
    fit=preview(model,frame,opening,lamp,out)
    report=dict(connected_stock_before=before,connected_stock_after=after,
                light_disk=lamp,lit_shape_iou=fit)
    (out/'check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','camera','plan','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.source,args.camera,args.plan,args.out)
