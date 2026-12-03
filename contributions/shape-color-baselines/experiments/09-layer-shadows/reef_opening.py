"""Search legal Reef starting arrangements that read as a cube from the opening view."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

from cinematic_take import keys, place
from connected_cover import ray_system
from render import load_model, transform
from search import lattice, layer_mask, move, poses, rotate


CAMERAS = ((-29,19),(-44,24),(29,19),(44,24),(-61,17),(61,17))
TURNS = tuple(product(range(3),(-1,0,1),(-1,1)))


def cube_maps(n,world):
    size=2*n+1
    corners=np.array(list(product((-n/2,n/2),repeat=3)))
    mapped, targets = [], []
    for yaw,pitch in np.deg2rad(CAMERAS):
        right=np.array([np.cos(yaw),-np.sin(yaw),0.])
        forward=np.array([np.sin(yaw)*np.cos(pitch),np.cos(yaw)*np.cos(pitch),-np.sin(pitch)])
        projection=np.stack((right,-np.cross(right,forward)),axis=1)
        bounds=corners@projection+n
        outline=Image.new('1',(size,size))
        ImageDraw.Draw(outline).polygon([tuple(bounds[i]) for i in ConvexHull(bounds).vertices],fill=1)
        target=np.asarray(outline).ravel()
        xy=np.rint(world@projection+n).astype(np.int32)
        mapped.append(xy[:,1]*size+xy[:,0])
        targets.append(target)
    return size, np.stack(mapped), np.stack(targets)


def grid_ids(p,n):
    return np.ravel_multi_index((p+n//2).T,(n,)*3)


def map_views(points,n,size,rays,targets):
    ids=grid_ids(points,n)
    results=[]
    for mapped,target in zip(rays,targets):
        occupancy=np.bincount(mapped[ids],minlength=size*size)>0
        # Box silhouette covers the broad faces; repeated holes count against the score.
        solid=ndimage.binary_closing(occupancy.reshape(size,size),iterations=1).ravel()|occupancy
        results.append(np.count_nonzero(solid&target)/np.count_nonzero(solid|target))
    return np.array(results)


def arrangements(points,n,size,rays,targets,steps):
    frontier=[(0.,(),points)]
    best_order=[]
    visited={points.tobytes()}
    for level in range(1,steps+1):
        ranked=[]
        for _,route,body in frontier:
            last=route[-1] if route else None
            for axis,layer,sign in TURNS:
                if last==(axis,layer,-sign):
                    continue
                shape=move(body,n,(axis,layer,sign))
                if shape.tobytes() in visited:
                    continue
                visited.add(shape.tobytes())
                values=map_views(shape,n,size,rays,targets)
                best=int(values.argmax())
                ranked.append((float(values[best]),(*route,(axis,layer,sign)),shape,best))
        ranked.sort(key=lambda row:(row[0],row[1]),reverse=True)
        best_order.extend(ranked[:4])
        frontier=[item[:3] for item in ranked[:22]]
        print('Depth',level,'checked',len(ranked),'best',ranked[0][0],flush=True)
    return sorted(best_order,key=lambda row:row[0]-.016*len(row[1]),reverse=True)


def show_candidates(model,camera,out,cases):
    info,scene,tags,_,_ = load_model(model,.055,(560,315),1,.62,'gallery',signed=True,
                       penumbra=.29,tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=camera,
                       cavity_strength=.48)
    scene.environment='patina'
    scene.prepare_satin()
    camera=keys(json.loads(camera.read_bytes()))
    board=Image.new('RGB',(1120,340*((len(cases)+1)//2)),'#142127')
    words=ImageDraw.Draw(board)
    for j,entry in enumerate(cases):
        value,route,_,view_index=entry
        mesh,normals,slots=scene.faces,scene.normal,tags.copy()
        for axis,layer,sign in route:
            selected=layer_mask(slots,scene.n,axis,layer)
            mesh,normals=transform(mesh,normals,selected,axis,sign*np.pi/2)
            slots[selected]=np.rint(rotate(slots[selected],axis,sign*np.pi/2)).astype(slots.dtype)
        placement=camera.copy()
        placement[:2]=CAMERAS[view_index]
        placement[2:5]=np.array([.18,-.06,1.48])
        place(scene,placement)
        still=scene.render(mesh,normals)
        col,row=j%2,j//2
        board.paste(still,(col*560,row*340+22))
        words.text((col*560+9,row*340+3),f"{len(route)} turns, cube silhouette {value:.3f}",fill='#ebe0c7')
    board.save(out,quality=94)


def find(model,camera,out,steps):
    info=json.loads(model.with_suffix('.json').read_bytes())
    n=info['n']
    with np.load(model) as saved:
        points,shadows=(saved[key] for key in ('points','shadows'))
    world=lattice(n)
    size,rays,box=cube_maps(n,world)
    _,_,supported=ray_system(world,points,shadows,info,False)
    fill=world[supported]
    out.mkdir(parents=True,exist_ok=True)
    initial=map_views(points,n,size,rays,box)
    base=arrangements(points,n,size,rays,box,steps)
    pool=[(float(initial.max()),(),points,int(initial.argmax()))]+base[:7]
    show_candidates(model,camera,out/'cube-pose-trials.jpg',pool)
    result=[]
    for value,route,_,view_index in pool:
        advanced=poses(fill,n,route)[-1]
        possible=map_views(advanced,n,size,rays,box)
        result.append(dict(cube_iou=value,opening_route=[(a,b,-s) for a,b,s in reversed(route)],
                           toward_opening=route,yaw_pitch=CAMERAS[view_index],
                           full_support_cube_iou=float(possible[view_index])))
    (out/'cube-poses.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result[:4],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--depth',type=int,default=5)
    a=p.parse_args()
    find(a.model,a.camera,a.out,a.depth)

