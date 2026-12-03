"""Smooth the visible sculpture while locking its mesh near important shadow edges."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from continuous import smooth_normals
from mesh_relax import relax
from render import load_model,transform
from search import layer_mask,metrics,rotate


def checkpoint_positions(positions,centers,n,moves,checkpoints):
    active=centers.copy()
    current=positions.copy()
    for index in range(checkpoints[-1]+1):
        if index in checkpoints:
            yield current.copy()
        if index==checkpoints[-1]:
            break
        axis,layer,sign=moves[index]
        mask=layer_mask(active,n,axis,layer)
        current[mask]=rotate(current[mask],axis,sign*np.pi/2)
        active[mask]=np.rint(rotate(active[mask],axis,sign*np.pi/2)).astype(active.dtype)


def photograph(scene,shape,normals,centers,info,goals):
    moves,checks=info['moves'],info['checkpoints']
    result=[]
    slots=centers.copy()
    for state in range(checks[-1]+1):
        if state in checks:
            photo=scene.render(shape,normals)
            mask=scene.shadow.copy()
            reference=goals[checks.index(state)]
            score=float(metrics(scene.wall_mask()[None],reference[None])[0])
            result.append((photo,mask,score))
        if state==checks[-1]:
            break
        axis,layer,sign=moves[state]
        active=layer_mask(slots,scene.n,axis,layer)
        shape,normals=transform(shape,normals,active,axis,sign*np.pi/2)
        slots[active]=np.rint(rotate(slots[active],axis,sign*np.pi/2)).astype(slots.dtype)
    return result


def mesh_quality(before,after):
    changes=np.linalg.norm(after-before,axis=-1)
    def areas(mesh):
        return .5*np.linalg.norm(np.cross(mesh[:,1]-mesh[:,0],mesh[:,2]-mesh[:,0]),axis=1).sum()
    return dict(average_vertex_shift=float(changes.mean()),fraction_moved_over_half=float((changes>.5).mean()),
                p99_shift=float(np.quantile(changes,.99)),max_shift=float(changes.max()),
                relative_surface_area=float(areas(after)/areas(before)))


def run(model,framing,out,environment):
    clearance=.055
    info,scene,slots,_,targets=load_model(model,clearance,(784,441),1,.62,'gallery',signed=True,
                                         tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=framing,
                                         cavity_strength=.48)
    n=info['n']
    original=scene.faces
    normals=scene.normal
    scene.environment=environment
    scene.prepare_satin()
    scene.prepare_canvas()
    baseline=photograph(scene,original,normals,slots,info,targets)
    room=[ndimage.distance_transform_edt(mask)/scene.light_step for _,mask,_ in baseline]
    out.mkdir(parents=True,exist_ok=True)
    measurement={}
    designs=(('unconstrained',None,None,120,1.45),('edge-locked',.51,1.8,120,1.45),('deep-edge-locked',.39,1.24,310,2.25))
    sheet=Image.new('RGB',(1416,(len(designs)+1)*287),'#18232a')
    draw=ImageDraw.Draw(sheet)
    for j,(photo,_,_) in enumerate(baseline):
        sheet.paste(photo.resize((470,264),Image.Resampling.LANCZOS),(j*472,21))
    draw.text((12,6),'Original carved surface',fill='#f0e4cc')
    for i,(name,edge,ramp,passes,cap) in enumerate(designs,1):
        retained=[]
        def caught(vertices,groups):
            projected=[scene.light_coordinates(positions) for positions in
                       checkpoint_positions(vertices,groups,n,info['moves'],info['checkpoints'])]
            bounds=np.stack([ndimage.map_coordinates(field,points[:,:2].T[::-1],order=1,mode='constant')
                             for points,field in zip(projected,room)]).min(axis=0)
            mobility=np.clip((bounds-edge)/ramp,0.,1.)
            retained.append(float((mobility<=1e-8).mean()))
            return mobility
        softened,normal=relax(original,normals,slots,(n//3-clearance)*.5,passes,cap,caught if edge is not None else None)
        if edge is not None:
            slots_valid=abs(softened-slots[:,None])<=(n//3-clearance)*.5+1e-9
            if not slots_valid.all():
                raise ValueError('Relaxed surface has a vertex across a rotation seam.')
        scene.faces=softened
        scene.normal=smooth_normals(softened,normal)
        scene.prepare_satin()
        seen=photograph(scene,softened,scene.normal,slots,info,targets)
        before=np.stack([image[1] for image in baseline])
        after=np.stack([image[1] for image in seen])
        quality=dict(mesh_quality(original,softened),locked_vertex_ratio=retained[0] if retained else 0.,
                     exact_wall_iou_to_reference=metrics(after,before).tolist(),
                     actual_hero_iou=[entry[2] for entry in seen])
        measurement[name]=quality
        for j,(photo,_,_) in enumerate(seen):
            sheet.paste(photo.resize((470,264),Image.Resampling.LANCZOS),(j*472,i*287+21))
        draw.text((12,i*287+6),name,fill='#f0e4cc')
        np.savez_compressed(out/f'{name}.npz',faces=softened,normal=scene.normal,slots=slots)
        print(name,quality,flush=True)
    sheet.save(out/'surface-comparison.jpg',quality=93)
    report=dict(held_poses=info['checkpoints'],before_hero_iou=[entry[2] for entry in baseline],
                shadow_resolution=list(baseline[0][1].shape),variants=measurement)
    (out/'mesh-and-wall.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('framing',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--environment',choices=('patina','plaster','bronze'),default='patina')
    a=p.parse_args()
    run(a.model,a.framing,a.out,a.environment)
