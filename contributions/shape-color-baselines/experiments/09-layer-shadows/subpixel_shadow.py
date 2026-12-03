"""Recover small light leaks by restoring selectively removed material from the same sculpture."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from continuous import volume_surface
from organic_hull import body_stats
from render import e04,transform
from search import depth_audit,layer_mask,poses,project,rotate


def raster(body,info,tilt,smooth,seam):
    n=info['n']
    mesh,normals,_,tags=volume_surface(body,n,seam,smooth,protect_thin=True)
    slope=np.tan(np.deg2rad(tilt))
    step=10 if n<=51 else 8
    size=round(1.72*n*step)+1
    origin=np.array([-.86*n,.86*n])
    faces=np.arange(len(mesh)*4,dtype=np.int32).reshape(-1,4)
    triangles=faces[:,[0,1,2,0,2,3]].reshape(-1,3)
    pictures=[]
    for index in range(len(info['moves'])+1):
        if index in info['checkpoints']:
            x,y,z=mesh.reshape(-1,3).T
            light=np.column_stack(((x-y*slope[0]-origin[0])*step,
                                   (origin[1]-z+y*slope[1])*step,y))
            depth,_=e04.rasterize(light,triangles,size,size)
            pictures.append(np.isfinite(depth))
        if index<len(info['moves']):
            axis,layer,sign=info['moves'][index]
            use=layer_mask(tags,n,axis,layer)
            angle=sign*np.pi/2
            mesh,normals=transform(mesh,normals,use,axis,angle)
            tags[use]=np.rint(rotate(tags[use],axis,angle)).astype(tags.dtype)
    return np.stack(pictures),step,origin


def enclosed_flecks(shadow,limit):
    holes=ndimage.binary_fill_holes(shadow)&~shadow
    groups,_=ndimage.label(holes)
    populations=np.bincount(groups.ravel())
    return holes&(populations[groups]<=limit)


def desired(current,original,step):
    templates=[]
    blocked=[]
    for mask,shape in zip(current,original):
        support=ndimage.binary_erosion(shape,iterations=2)
        inside=enclosed_flecks(mask,round(.45*step**2))
        thin=(ndimage.binary_closing(mask,iterations=2)&~mask)
        repairs=(support&~mask)|(inside|thin)&ndimage.binary_dilation(shape,iterations=1)
        templates.append(repairs)
        blocked.append(support|inside)
    return np.stack(templates),np.stack(blocked)


def windows(candidates,info,tilt,step,origin,shape):
    n=info['n']
    pose=poses(candidates,n,info['moves'])
    place=np.stack([pose[k] for k in info['checkpoints']])
    slope=np.tan(np.deg2rad(tilt))
    x,y,z=place.transpose(2,0,1)
    u=(x-y*slope[0]-origin[0])*step
    v=(origin[1]-z+y*slope[1])*step
    span=.48*(1+abs(slope))*step
    low_x=np.floor(u-span[0]).astype(int).clip(0,shape[2]-1)
    high_x=np.ceil(u+span[0]).astype(int).clip(0,shape[2]-1)+1
    low_y=np.floor(v-span[1]).astype(int).clip(0,shape[1]-1)
    high_y=np.ceil(v+span[1]).astype(int).clip(0,shape[1]-1)+1
    return low_x,high_x,low_y,high_y


def fill(failures,boxes,unused,limit):
    x0,x1,y0,y1=boxes
    slots=np.arange(len(failures))[:,None]
    elected=[]
    leftover=failures.copy()
    for _ in range(limit):
        integral=np.pad(leftover.astype(np.int32),((0,0),(1,0),(1,0))).cumsum(1).cumsum(2)
        benefit=(integral[slots,y1,x1]-integral[slots,y1,x0]-integral[slots,y0,x1]+integral[slots,y0,x0]).sum(0)
        benefit[~unused]=-1
        selected=int(np.argmax(benefit))
        if benefit[selected]<5:
            break
        for i in range(len(failures)):
            leftover[i,y0[i,selected]:y1[i,selected],x0[i,selected]:x1[i,selected]]=False
        elected.append(selected)
        unused[selected]=False
    return elected


def adjacent(body,options,n):
    region=np.zeros((n,)*3,dtype=bool)
    region[tuple((body+n//2).T)]=True
    active=np.zeros_like(region)
    width=n//3
    for x,y,z in product(range(0,n,width),repeat=3):
        section=np.s_[x:x+width,y:y+width,z:z+width]
        active[section]=ndimage.binary_dilation(region[section])
    return active[tuple((options+n//2).T)]


def run(base,carved,out,tilt,smooth,seam,rounds):
    info=json.loads(carved.with_suffix('.json').read_bytes())
    n=info['n']
    with np.load(base) as data:
        uncut=data['points']
    with np.load(carved) as data:
        starting,targets,reference,depth_before=[data[key] for key in ('points','targets','shadows','depth_shadows')]
    full=np.ones((n,)*3,dtype=bool)
    full[tuple((starting+n//2).T)]=False
    options=uncut[full[tuple((uncut+n//2).T)]]
    expected,step,origin=raster(uncut,info,tilt,smooth,seam)
    before,_,_=raster(starting,info,tilt,smooth,seam)
    missing,guard=desired(before,expected,step)
    boxes=windows(options,info,tilt,step,origin,expected.shape)
    unused=np.ones(len(options),dtype=bool)
    out.mkdir(parents=True,exist_ok=True)
    geometry=starting
    last=before
    history=[]
    best=(int((guard&~before).sum()),geometry,last)
    def counts(views):
        return [(int((required&~body).sum()),int(enclosed_flecks(body,round(.45*step**2)).sum()))
                for required,body in zip(guard,views)]
    for step_id in range(rounds):
        eligible=unused&adjacent(geometry,options,n)
        added=fill(missing,boxes,eligible,47)
        if not added:
            break
        unused[added]=False
        geometry=np.concatenate((geometry,options[added]))
        last,_,_=raster(geometry,info,tilt,smooth,seam)
        missing,_=desired(last,expected,step)
        damage=int((guard&~last).sum())
        event=dict(step=step_id+1,added=len(geometry)-len(starting),dark_leaks=counts(last),loss=damage)
        if damage<best[0]:
            best=(damage,geometry.copy(),last.copy())
        history.append(event)
        print(json.dumps(event),flush=True)
    _,material,after=best
    itinerary=poses(material,n,info['moves'])
    views=np.stack([project(itinerary[i],n) for i in info['checkpoints']])
    np.testing.assert_array_equal(views,reference)
    depth,states=depth_audit(material,n)
    np.testing.assert_array_equal(depth,depth_before)
    report=dict(same_67_voxel_masks=True,actual_light_resolution=list(before.shape[1:]),
                fixed_mesh_clearance=seam,fixed_light_angle=tilt,added=len(material)-len(starting),
                before=counts(before),after=counts(after),uncarved=counts(expected),history=history,
                components_before=body_stats(starting,n)['components'],components_after=body_stats(material,n)['components'])
    if report['components_after']>report['components_before']:
        raise RuntimeError('The repairs created a floating piece.')
    meta=dict(info,subpixel_repair=report,depth_states=states,voxels=len(material))
    np.savez_compressed(out/'repaired.npz',points=material,targets=targets,shadows=views,depth_shadows=depth)
    (out/'repaired.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    (out/'repair-audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('carved',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--tilt',nargs=2,type=float,default=(.65,.55))
    parser.add_argument('--smooth',type=float,default=.62)
    parser.add_argument('--clearance',type=float,default=.095)
    parser.add_argument('--rounds',type=int,default=4)
    a=parser.parse_args()
    run(a.base,a.carved,a.out,tuple(a.tilt),a.smooth,a.clearance,a.rounds)
