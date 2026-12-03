"""Connect material inside each independently rotating slot while checking wall spill."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from export_relief import inspect
from guarded_surface import photograph
from join_volumetric_slabs import join
from organic_hull import body_stats
from render import load_model
from search import depth_audit,lattice,metrics,pixel_ids,poses,project


TILT=(.65,.55)
CONNECTIVITY=ndimage.generate_binary_structure(3,1)


def casts(full,n,moves):
    slope=np.tan(np.deg2rad(TILT))
    ordinary=[]
    oblique=[]
    for state in poses(full,n,moves):
        ordinary.append(pixel_ids(state,n))
        x,y,z=state.T
        col=np.rint(n//2+x-y*slope[0]).astype(int)
        row=np.rint(n//2-z+y*slope[1]).astype(int)
        visible=(col>=0)&(col<n)&(row>=0)&(row<n)
        oblique.append(np.where(visible,row*n+col,n*n))
    return np.stack(ordinary),np.stack(oblique)


def ray_mask(rays,shape,n):
    return np.stack([np.bincount(row[shape.ravel()],minlength=n*n+1)>0 for row in rays])


def distance_cost(rays,masks,n):
    cost=np.zeros(rays[0].shape,dtype=np.float32)
    for row,shape in zip(rays,masks):
        clear=~shape[:n*n].reshape(n,n)
        distance=ndimage.distance_transform_edt(clear)
        penalty=np.r_[clear.ravel()*(1.+.7*distance.ravel()),3.]
        cost+=penalty[row]
    return cost.reshape((n,)*3)


def links(body,permitted,price,thickness):
    capacity,_=ndimage.label(permitted,CONNECTIVITY)
    sewn=body.copy()
    for part in np.unique(capacity[body]):
        if not part:
            continue
        region=capacity==part
        seed=body&region
        pieces,count=ndimage.label(seed,CONNECTIVITY)
        if count<=1:
            continue
        sizes=np.bincount(pieces.ravel())
        sizes[0]=0
        biggest=pieces==int(np.argmax(sizes))
        grown,_=join(seed,biggest,region,price,thickness)
        sewn|=grown
    return sewn


def build(previous,permitted,weights,n,thickness):
    width=n//3
    body=previous.copy()
    per_slot=[]
    for start in product(range(0,n,width),repeat=3):
        region=tuple(slice(first,first+width) for first in start)
        segment=body[region]
        _,count=ndimage.label(segment,CONNECTIVITY)
        if count<2:
            continue
        allowable=permitted[region]|segment
        chosen=links(segment,allowable,weights[region],thickness)
        _,next_count=ndimage.label(chosen,CONNECTIVITY)
        per_slot.append(dict(center=[origin+width//2-n//2 for origin in start],before=count,after=next_count,
                             added=int((chosen&~segment).sum())))
        body[region]=chosen
    return body,per_slot


def topology(scene,slots):
    patches=[]
    for slot in np.unique(slots,axis=0):
        mask=(slots==slot).all(axis=1)
        geom=scene.faces[mask,:3].copy()
        normal=scene.normal[mask]
        cross=np.cross(geom[:,1]-geom[:,0],geom[:,2]-geom[:,0])
        reversed_=np.einsum('ij,ij->i',cross,normal)<0
        geom[reversed_]=geom[reversed_][:,[0,2,1]]
        summary=inspect(geom)
        patches.append(dict(slot=slot.tolist(),**{key:summary[key] for key in ('surface_components','boundary_edges','nonmanifold_edges')}))
    return patches


def open_scene(model,framing,dimensions=(776,436)):
    info,stage,tags,_,masks=load_model(model,.055,dimensions,1,.62,'gallery',signed=True,tilt=TILT,
                                      protect_thin=True,soft_normals=True,framing=framing,cavity_strength=.48)
    stage.environment='patina'
    stage.prepare_satin()
    stage.prepare_canvas()
    pictures=photograph(stage,stage.faces,stage.normal,tags,info,masks)
    return pictures,topology(stage,tags)


def study(model,framing,out):
    info=json.loads(model.with_suffix('.json').read_bytes())
    n=info['n']
    grid=lattice(n)
    with np.load(model) as data:
        seed,goals=data['points'],data['targets']
    initial=np.zeros((n,)*3,dtype=bool)
    initial[tuple((seed+n//2).T)]=True
    normal,slant=casts(grid,n,info['moves'])
    paired=np.concatenate((normal,slant),axis=0)
    before=ray_mask(paired,initial,n)
    count=len(normal)
    holds=np.r_[info['checkpoints'],np.array(info['checkpoints'])+count]
    exact=np.take_along_axis(before,paired,axis=1)
    all_permitted=exact.all(axis=0).reshape((n,)*3)
    held_permitted=exact[holds].all(axis=0).reshape((n,)*3)
    penalty=distance_cost(paired[holds],before[holds],n)
    secondary=distance_cost(paired,before,n)
    out.mkdir(parents=True,exist_ok=True)
    base,original_topology=open_scene(model,framing)
    variants=(('all-holds',all_permitted,1.+.2*penalty,0),('three-holds',held_permitted,1.+.3*secondary,1),
              ('joined',np.ones_like(initial),1.+9*penalty+.37*secondary,0),
              ('joined-thick',np.ones_like(initial),1.+10*penalty+.52*secondary,1))
    board=Image.new('RGB',(1416,285*(len(variants)+1)),'#19232b')
    draw=ImageDraw.Draw(board)
    reports={}
    for j,(photo,_,_) in enumerate(base):
        board.paste(photo.resize((470,263),Image.Resampling.LANCZOS),(472*j,20))
    draw.text((14,6),'Original carved geometry',fill='#efe3cb')
    for i,(name,allowed,price,width) in enumerate(variants,1):
        body,details=build(initial,allowed,price,n,width)
        stencil=ray_mask(paired,body,n)
        if name=='all-holds':
            np.testing.assert_array_equal(stencil,before)
        elif name=='three-holds':
            np.testing.assert_array_equal(stencil[holds],before[holds])
        part=grid[body.ravel()]
        walked=poses(part,n,info['moves'])
        shadows=np.stack([project(walked[j],n) for j in info['checkpoints']])
        depth,audit=depth_audit(part,n)
        details=dict(id=name,slots=details,shape=body_stats(part,n),
                     three_hero_spill=(stencil[holds]&~before[holds]).sum(axis=1).tolist(),
                     distinct_depth_masks=int(audit['unique']))
        stamp=out/f'{name}.npz'
        np.savez_compressed(stamp,points=part,targets=goals,shadows=shadows,depth_shadows=depth,
                            added_points=grid[(body&~initial).ravel()])
        saved=dict(info,stitching=details,depth_states=audit)
        stamp.with_suffix('.json').write_text(json.dumps(saved,indent=2),encoding='utf-8')
        casts_,close=open_scene(stamp,framing)
        details.update(wall_reference_iou=[float(metrics(a[1][None],b[1][None])[0]) for a,b in zip(casts_,base)],
                       actual_hero_iou=[value[2] for value in casts_],surface_topologies=close)
        reports[name]=details
        for j,(photo,_,_) in enumerate(casts_):
            board.paste(photo.resize((470,263),Image.Resampling.LANCZOS),(472*j,20+285*i))
        draw.text((14,6+285*i),name,fill='#efe3cb')
        print(name,details['shape']['components'],details['wall_reference_iou'],flush=True)
    board.save(out/'stitched-compare.jpg',quality=93)
    (out/'stitch-study.json').write_text(json.dumps(dict(original_geometry=body_stats(seed,n),original_topology=original_topology,
                                                        variants=reports),indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    study(a.model,a.camera,a.out)
