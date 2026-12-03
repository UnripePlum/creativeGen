"""Grow the Reef's own solid pieces toward a cubical opening without adding a housing."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from cinematic_take import keys,place
from guarded_surface import photograph
from reef_opening import CAMERAS,arrangements,cube_maps,grid_ids,map_views
from refine_parts import label_parts
from render import load_model,transform
from search import depth_audit,lattice,layer_mask,metrics,pixel_ids,poses,project,rotate


NEIGHBORS=np.vstack((np.eye(3,dtype=int),-np.eye(3,dtype=int)))


def route_options(model,world,n,anchor,source,pose_limit):
    size,rays,cube=cube_maps(n,world)
    support=np.take_along_axis(source.reshape(3,-1),anchor,axis=1).all(axis=0)
    out=arrangements(world[support],n,size,rays,cube,pose_limit)
    current=map_views(model,n,size,rays,cube)
    choices=[(float(current.max()),(),int(current.argmax()))]
    chosen=set()
    for value,route,_,view in out:
        if len(route) in chosen:
            continue
        choices.append((float(value),route,view))
        chosen.add(len(route))
    return choices,size,rays,cube


def fill(world,n,start,anchor,goal,route,rays,box,size,view,relaxation):
    reference=goal.reshape(3,-1)
    full=np.zeros(n**3,dtype=bool)
    full[grid_ids(start,n)]=True
    separation=ndimage.distance_transform_edt(~full.reshape((n,)*3)).ravel()
    distance=np.stack([ndimage.distance_transform_edt(~mask).ravel()[ids] for mask,ids in zip(goal,anchor)])
    eligible=(distance.max(axis=0)<=2.05)&((distance>0).sum(axis=0)<=1)&(separation<=13)
    ids=np.flatnonzero(eligible)
    staged=poses(world[eligible],n,route)[-1]
    rotated=grid_ids(staged,n)
    screen=rays[view,rotated]
    x,y,z=staged.T
    from_edge=(n//2)-np.sort(np.abs(staged),axis=1)
    outline=np.exp(-.16*from_edge[:,1])*.4 + .6*np.exp(-.11*from_edge[:,2])
    # Leave diagonal channels through the exterior material rather than installing wall panels.
    grain=(np.cos(.43*x+.185*y-.24*z+1.0)*np.cos(.19*x+.31*z-.1*y))
    rating=2.1*outline+.24*grain-.035*separation[ids]-.88*distance[:,ids].sum(axis=0)
    initial_view=poses(start,n,route)[-1]
    already=np.zeros(size*size,dtype=bool)
    already[rays[view,grid_ids(initial_view,n)]]=True
    seen=reference.copy()
    caps=np.ceil(reference.sum(axis=1)*relaxation).astype(int)
    budget=np.zeros(3,dtype=int)
    cells=(world[ids]+n//2)//(n//3)
    coordinates=world[ids]+n//2
    added=0
    for sweep in range(5):
        score=rating+(~already[screen])*.73
        ordered=np.argsort(-score,kind='stable')
        previous=added
        for row in ordered:
            i=ids[row]
            if full[i] or added>=12400:
                continue
            pix=anchor[:,i]
            unseen=~seen[np.arange(3),pix]
            if (budget+unseen>caps).any():
                continue
            neighbors=coordinates[row]+NEIGHBORS
            within=(neighbors//(n//3)==cells[row]).all(axis=1)
            if not within.any():
                continue
            nearby=np.ravel_multi_index(neighbors[within].T,(n,)*3)
            minimum_neighbors=1 if not already[screen[row]] and (score[row]>1.05 or sweep<3) else 2
            if full[nearby].sum()<minimum_neighbors:
                continue
            if already[screen[row]] and score[row]<(.33 if relaxation else .42):
                continue
            full[i]=True
            seen[np.arange(3),pix]=True
            budget+=unseen
            already[screen[row]]=True
            added+=1
        if added==previous:
            break
    output=world[full]
    cast=poses(output,n,route)[-1]
    value=map_views(cast,n,size,rays,box)
    return output,budget,value.tolist()


def photos(model,camera,out,entries):
    base=json.loads(camera.read_bytes())
    board=Image.new('RGB',(1440,344*len(entries)),'#19272a')
    draw=ImageDraw.Draw(board)
    report=[]
    for row,(label,source,route,angle) in enumerate(entries):
        spec,scene,slots,_,targets=load_model(source,.055,(480,270),1,.62,'gallery',signed=True,
                  penumbra=.29,tilt=(.65,.55),protect_thin=True,soft_normals=True,
                  framing=camera,cavity_strength=.48)
        scene.environment='patina'
        scene.prepare_satin()
        pose=keys(base)
        pose[:2]=angle
        pose[2:5]=(.31,-.035,1.38)
        place(scene,pose)
        mesh,normals=scene.faces,scene.normal
        centers=slots.copy()
        for axis,layer,sign in route:
            select=layer_mask(centers,scene.n,axis,layer)
            mesh,normals=transform(mesh,normals,select,axis,sign*np.pi/2)
            centers[select]=np.rint(rotate(centers[select],axis,sign*np.pi/2)).astype(centers.dtype)
        image=scene.render(mesh,normals)
        board.paste(image,(0,row*344+24))
        image.save(out/f'{label}-opening.jpg',quality=95)
        draw.text((8,row*344+5),label+'  |  opening / boat / wave',fill='#e5dcc8')
        place(scene,keys(base))
        reference=photograph(scene,scene.faces,scene.normal,slots,spec,targets)
        for j,(picture,_,_) in enumerate(reference[:2],1):
            board.paste(picture,(j*480,row*344+24))
        report.append(dict(name=label,wall_iou=[r[-1] for r in reference]))
    board.save(out/'physical-comparison.jpg',quality=94)
    (out/'wall-validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report,flush=True)


def fit(model,camera,out):
    spec=json.loads(model.with_suffix('.json').read_bytes())
    n=spec['n']
    with np.load(model) as data:
        original,anchor_shadows,targets=(data[k] for k in ('points','shadows','targets'))
    world=lattice(n)
    stages=poses(world,n,spec['moves'])
    anchor=np.stack([pixel_ids(stages[i],n) for i in spec['checkpoints']])
    options,size,rays,box=route_options(original,world,n,anchor,anchor_shadows,4)
    out.mkdir(parents=True,exist_ok=True)
    variants=[]
    for i,(_,route,view) in enumerate(options):
        for relaxation in (0.,.038,.065):
            shape,spill,ranking=fill(world,n,original,anchor,anchor_shadows,route,rays,box,size,view,relaxation)
            body=poses(shape,n,spec['moves'])
            shadow=np.stack([project(body[i],n) for i in spec['checkpoints']])
            key = ranking[view]-.011*len(route)-.0015*float(np.mean(spill))
            variants.append((key,i,relaxation,shape,route,view,spill,ranking,shadow))
    variants.sort(key=lambda item:item[0],reverse=True)
    entries=[('Earlier Reef',model,variants[0][4],CAMERAS[variants[0][5]])]
    notes=[]
    seen=set()
    for key,index,relaxation,shape,route,view,spill,view_ious,shadow in variants:
        badge='strict' if relaxation==0 else f'spill-{round(relaxation*1000)}'
        name=f'{badge}-route-{index}'
        if badge in seen:
            continue
        seen.add(badge)
        depth,audit=depth_audit(shape,n)
        note=dict(opening_route=route,opening_camera=CAMERAS[view],open_match=view_ious[view],
                  extra_shadow_area=spill.tolist(),named_voxel_iou=metrics(shadow,targets).tolist(),
                  points=len(shape),components=len(label_parts(shape,n)))
        path=out/name
        np.savez_compressed(path,points=shape,targets=targets,shadows=shadow,depth_shadows=depth)
        path.with_suffix('.json').write_text(json.dumps(dict(spec,depth_states=audit,porous_opening=note),
                                                      indent=2),encoding='utf-8')
        notes.append(dict(name=name,merit=key,**note))
        entries.append((name,path.with_suffix('.npz'),route,CAMERAS[view]))
        print(notes[-1],flush=True)
    (out/'cube-fit.json').write_text(json.dumps(notes,indent=2),encoding='utf-8')
    photos(model,camera,out,entries)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','camera','out'):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    fit(a.model,a.camera,a.out)

