"""Carve the exposed slot faces while retaining the identifiable shadows."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from cinematic_take import keys,place
from continuous import smooth_normals
from guarded_surface import checkpoint_positions,photograph
from render import load_model,transform
from search import layer_mask,metrics,rotate


def vertices(faces,slots):
    limits=np.repeat(slots,4,axis=0)
    xyz=faces.reshape(-1,3)
    indexed=np.column_stack((limits,np.rint(xyz*1e6).astype(np.int64)))
    _,first,inverse=np.unique(indexed,axis=0,return_index=True,return_inverse=True)
    return xyz[first],limits[first],inverse


def inspect(model,camera,out):
    info,scene,tags,_,sketches=load_model(model,.055,(900,506),1,.62,'gallery',signed=True,
                                         penumbra=.29,tilt=(.65,.55),protect_thin=True,soft_normals=True,
                                         framing=camera,cavity_strength=.48)
    frame=keys(json.loads(camera.read_bytes()))
    baseline=scene.faces
    base_normal=scene.normal
    scene.environment='patina'
    scene.prepare_satin()
    place(scene,frame)
    held=photograph(scene,baseline,base_normal,tags,info,sketches)
    before=np.stack([h[1] for h in held])
    coords,groups,inverse=vertices(baseline,tags)
    spin=checkpoint_positions(coords,groups,scene.n,info['moves'],info['checkpoints'])
    signed=[]
    for positions,wall in zip(spin,before):
        uv=scene.light_coordinates(positions)
        distance=ndimage.distance_transform_edt(wall)/scene.light_step
        signed.append(ndimage.map_coordinates(distance,uv[:,:2].T[::-1],order=1,mode='constant'))
    margin=np.stack(signed).min(0)
    local=(coords-groups)
    slab=scene.n//3
    seam=slab/2-abs(local)
    proximity=np.clip((2.5-seam)/2.5,0.,1.)**1.7
    phase=np.arange(3)*2.21
    x=local[:,[1,2,0]]/slab
    z=local[:,[2,0,1]]/slab
    contour=.54+.46*np.cos(7.8*x+phase)*np.cos(6.3*z-phase)
    controls=[('original',0.,.65),('indentation',.68,.58),('carved',1.32,.65),('strong',2.25,.58)]
    board=Image.new('RGB',(1525,238*len(controls)),'#13242b')
    labels=ImageDraw.Draw(board)
    trial=[]
    out.mkdir(parents=True,exist_ok=True)
    for i,(tag,amplitude,guard) in enumerate(controls):
        mask=np.clip((margin-guard)/(max(1.,amplitude)+.18),0.,1.)
        relief=-np.sign(local)*proximity*contour*amplitude*mask[:,None]
        sculpt=(coords+relief)[inverse].reshape(baseline.shape)
        # New and old triangles keep the same winding before recomputing normals.
        before_norm=np.cross(baseline[:,1]-baseline[:,0],baseline[:,2]-baseline[:,0])
        after_norm=np.cross(sculpt[:,1]-sculpt[:,0],sculpt[:,2]-sculpt[:,0])
        side=np.sign((before_norm*base_normal).sum(1)[:,None])
        direction=side*after_norm/np.linalg.norm(after_norm,axis=1,keepdims=True).clip(1e-10)
        direction=smooth_normals(sculpt,np.where(side!=0,direction,base_normal))
        scene.faces=sculpt
        scene.normal=direction if amplitude else base_normal
        scene.prepare_satin()
        images=photograph(scene,sculpt,scene.normal,tags,info,sketches)
        picture=[]
        body=sculpt
        normal=scene.normal
        live=tags.copy()
        for j,(axis,layer,sign) in enumerate(info['moves']):
            rotating=layer_mask(live,scene.n,axis,layer)
            if j in (1,4,5):
                sampled,vector=transform(body,normal,rotating,axis,sign*.61*np.pi/2)
                picture.append(scene.render(sampled,vector))
            body,normal=transform(body,normal,rotating,axis,sign*np.pi/2)
            live[rotating]=np.rint(rotate(live[rotating],axis,sign*np.pi/2)).astype(live.dtype)
        photo=[images[1][0],*picture]
        for j,image in enumerate(photo):
            board.paste(image.resize((379,213),Image.Resampling.LANCZOS),(381*j,238*i+20))
        labels.text((11,238*i+4),tag,fill='#efe6cc')
        values = dict(name=tag, strength=amplitude,
                      displaced_vertices=int((np.linalg.norm(relief,axis=1)>.2).sum()),
                      max_displacement=float(np.linalg.norm(relief,axis=1).max()),
                      actual_shadow_iou_to_original=metrics(np.stack([x[1] for x in images]),before).tolist(),
                      new_volume_keeps_slot_bounds=bool((abs(sculpt-tags[:,None])<=slab/2+1e-5).all()))
        print(values,flush=True)
        trial.append(values)
        if amplitude:
            np.savez_compressed(out/f'{tag}.npz',faces=sculpt,normal=scene.normal,slots=tags)
    board.save(out/'slab-faces-compared.jpg',quality=94)
    (out/'slab-carve.json').write_text(json.dumps(trial,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    inspect(a.model,a.camera,a.out)
