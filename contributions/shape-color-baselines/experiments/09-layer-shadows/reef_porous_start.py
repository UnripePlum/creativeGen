"""Find a compact opening made of the Reef pieces and shadow-constrained material."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import ConvexHull

from adaptive_motion import TILT
from cinematic_take import hold_gestures, keys, place
from refine_parts import label_parts
from render import load_model, transform
from search import lattice, layer_mask, move, poses, rotate


VIEWS = ((-41,23),(-29,26),(-55,21),(41,23),(139,23))
TURNS = tuple(product(range(3),(-1,0,1),(-1,1)))


def rays(points, n):
    slope=np.tan(np.deg2rad(TILT))
    screen=np.rint(points[:,[0,2]]-points[:,1,None]*slope).astype(int)
    return np.clip(n//2-screen[:,1],0,n-1),np.clip(n//2+screen[:,0],0,n-1)


def rotated_slots(points,n,turns,values):
    result = points.astype(float)
    for (axis,layer,sign),value in zip(turns,values):
        part=layer_mask(points,n,axis,layer)
        result[part]=rotate(points[part],axis,sign*value*np.pi/2)
    return result


def support(world, original, spec, plan):
    n=spec['n']
    full=poses(world,n,spec['moves'])
    base=poses(original,n,spec['moves'])
    gestures=hold_gestures(plan,spec['checkpoints'])
    deficit=np.zeros(len(world))
    distances=[]
    for pose in spec['checkpoints']:
        turns,stroke,_=gestures[pose]
        for sample in [np.zeros(stroke.shape[1]),*stroke[np.linspace(0,len(stroke)-1,9).astype(int)]]:
            before=rotated_slots(base[pose],n,turns,sample)
            possible=rotated_slots(full[pose],n,turns,sample)
            original_mask=np.zeros((n,n),dtype=bool)
            original_mask[rays(before,n)]=True
            signed=ndimage.distance_transform_edt(~original_mask)
            np.maximum(deficit,signed[rays(possible,n)],out=deficit)
        neutral=np.zeros((n,n),dtype=bool)
        neutral[rays(base[pose],n)]=True
        distances.append((rays(full[pose],n),neutral))
    return deficit,distances


def grid_ids(points,n):
    return np.ravel_multi_index((points+n//2).T,(n,n,n))


def cavity_stock(world, original, eligible, n):
    filled=np.zeros(n**3,dtype=bool)
    filled[eligible]=True
    seed=np.zeros_like(filled)
    seed[grid_ids(original,n)]=True
    filled |= seed
    step=n//3
    volume=filled.reshape((n,)*3)
    seed=seed.reshape((n,)*3)
    for a,b,c in product(range(0,n,step),repeat=3):
        sl=np.s_[a:a+step,b:b+step,c:c+step]
        groups,num=ndimage.label(volume[sl])
        volume[sl]=np.isin(groups,np.unique(groups[seed[sl]])) if seed[sl].any() else False
        if num==0:
            continue
    return world[filled]


def projection_maps(world,n):
    size=2*n+1
    half=.79*n/2
    corners=np.array(list(product((-half,half),repeat=3)))
    packed,targets=[],[]
    for yaw,pitch in np.deg2rad(VIEWS):
        right=np.array([np.cos(yaw),-np.sin(yaw),0])
        facing=np.array([np.sin(yaw)*np.cos(pitch),np.cos(yaw)*np.cos(pitch),-np.sin(pitch)])
        project=np.stack((right,-np.cross(right,facing)),axis=1)
        coords=np.rint(world@project+n).astype(int)
        packed.append(coords[:,1]*size+coords[:,0])
        hull=corners@project+n
        canvas=Image.new('1',(size,size))
        ImageDraw.Draw(canvas).polygon(tuple(map(tuple,hull[ConvexHull(hull).vertices])),fill=1)
        targets.append(np.asarray(canvas).ravel())
    return np.asarray(packed),np.asarray(targets),size


def score(points,n,mapped,targets,size):
    indices=grid_ids(points,n)
    images=np.asarray([(np.bincount(coords[indices],minlength=size*size)>0) for coords in mapped])
    overlap=(images&targets).sum(axis=1)/(images|targets).sum(axis=1)
    # Broad coverage in several views is preferable to a single lucky camera.
    return float(.65*overlap[0]+.35*overlap.mean()),overlap


def search(points,n,mapped,targets,size):
    weight,views=score(points,n,mapped,targets,size)
    frontier=[(weight,(),points,views)]
    best=frontier.copy()
    for depth in range(3):
        candidates=[]
        for _,course,body,_ in frontier:
            for turn in TURNS:
                if course and (*turn[:2],-turn[2])==course[-1]:
                    continue
                shape=move(body,n,turn)
                value,views=score(shape,n,mapped,targets,size)
                candidates.append((value,(*course,turn),shape,views))
        candidates.sort(key=lambda row:row[0],reverse=True)
        frontier=candidates[:12]
        best.extend(frontier[:3])
    return sorted(best,key=lambda row:row[0]-.008*len(row[1]),reverse=True)


def save_model(path, points, spec, targets, opening):
    stored=dict(spec,porous_start_route=opening,voxels=len(points),components=len(label_parts(points,spec['n'])))
    path.with_suffix('.json').write_text(json.dumps(stored,indent=2),encoding='utf-8')
    staged=poses(points,spec['n'],spec['moves'])
    masks=[]
    for pose in spec['checkpoints']:
        mask=np.zeros((spec['n'],spec['n']),dtype=bool)
        mask[rays(staged[pose],spec['n'])]=True
        masks.append(mask)
    np.savez_compressed(path,points=points,shadows=np.asarray(masks),targets=targets)


def photograph(path,camera,opening):
    spec,scene,tags,_,_=load_model(path,.07,(480,360),1,.68,'gallery',signed=True,
                                   penumbra=.22,tilt=TILT,protect_thin=True,soft_normals=True,
                                   framing=camera,cavity_strength=.48)
    scene.environment='patina'
    scene.prepare_satin()
    mesh,normals=scene.faces,scene.normal
    for axis,slab,sign in opening:
        subset=layer_mask(tags,scene.n,axis,slab)
        mesh,normals=transform(mesh,normals,subset,axis,sign*np.pi/2)
        tags[subset]=np.rint(rotate(tags[subset],axis,sign*np.pi/2)).astype(tags.dtype)
    framing=keys(json.loads(camera.read_bytes()))
    images=[]
    for yaw,pitch in (VIEWS[0],VIEWS[3]):
        framing[:5]=[yaw,pitch,.06,.035,1.23]
        place(scene,framing)
        images.append(scene.render(mesh,normals))
    return images


def run(model,camera,source,out):
    spec=json.loads(model.with_suffix('.json').read_bytes())
    plan=json.loads(source.read_bytes())
    n=spec['n']
    with np.load(model) as data:
        original,targets=data['points'],data['targets']
    world=lattice(n)
    allowance,neutral=support(world,original,spec,plan)
    mapped,boxes,size=projection_maps(world,n)
    out.mkdir(parents=True,exist_ok=True)
    cases=[]
    for radius in (0.,2.0,3.7,5.3,7.0):
        stock=cavity_stock(world,original,allowance<=radius,n)
        best=search(stock,n,mapped,boxes,size)
        for _,route,_,_ in best[:2]:
            # Retain a box-like core and the original rays, then prune unattached growth.
            opening=poses(world,n,route)[-1]
            shell=np.max(np.abs(opening),axis=1)
            compact=(shell<=.405*n)
            points=cavity_stock(world,original,(allowance<=radius)&compact,n)
            value,views=score(poses(points,n,route)[-1],n,mapped,boxes,size)
            indices=grid_ids(points,n)
            shadow_fit=[]
            for (y,x),reference in neutral:
                cast=np.zeros_like(reference)
                cast[y[indices],x[indices]]=True
                shadow_fit.append(float((cast&reference).sum()/(cast|reference).sum()))
            cases.append(dict(radius=radius,cube_score=value,views=views.tolist(),points=len(points),
                              shadows=shadow_fit,route=route,stock=points))
        print('Radius',radius,'coverage',round(cases[-1]['cube_score'],3),'wall retention',cases[-1]['shadows'],flush=True)
    for i,item in enumerate(cases):
        item['id']=i
    candidates=[max((item for item in cases if item['radius']==radius),key=lambda item:item['cube_score'])
                for radius in (0.,2.0,3.7,5.3,7.0)]
    board=Image.new('RGB',(960,384*(len(candidates)+1)),'#162527')
    draw=ImageDraw.Draw(board)
    font=ImageFont.truetype('segoeui.ttf',17)
    rows=[('Current body',model,[],None)]
    for item in candidates:
        path=out/f"shape-{item['id']}.npz"
        save_model(path,item['stock'],spec,targets,item['route'])
        label=f"Trial {item['id']}   cube coverage {item['cube_score']:.2f}   lowest shadow match {min(item['shadows']):.2f}"
        rows.append((label,path,item['route'],item['id']))
    for index,(label,path,opening,case_id) in enumerate(rows):
        images=photograph(path,camera,opening)
        draw.text((12,384*index+2),label,font=font,fill='#f5e6c5')
        for column,still in enumerate(images):
            board.paste(still,(480*column,384*index+24))
        if case_id is not None:
            images[0].save(out/f'opening-{case_id}.png')
    board.save(out/'opening-comparison.jpg',quality=93)
    (out/'trials.json').write_text(json.dumps([{k:v for k,v in row.items() if k!='stock'} for row in cases],indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('model','camera','plan','out'):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    run(args.model,args.camera,args.plan,args.out)
