"""Inverse-design graded absorption while keeping the original moving voxel sculpture."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage, optimize, sparse

from optical_depth import thickness
from render import e04,load_model,transform
from search import layer_mask, pixel_ids, poses, rotate


def inverse_system(body,n,moves,anchors):
    visited=poses(body,n,moves)
    p=np.stack([pixel_ids(visited[i],n) for i in anchors])
    pixels=p+np.arange(len(p))[:,None]*n*n
    row=np.unique(pixels.ravel())
    incidence=sparse.csr_matrix((np.ones(p.size),(np.searchsorted(row,pixels.ravel()),
                       np.tile(np.arange(len(body)),len(p)))),shape=(len(row),len(body)))
    order=np.zeros((n,n,n),dtype=np.int32)-1
    coord=body+n//2
    order[tuple(coord.T)]=np.arange(len(body))
    slots=coord//(n//3)
    pairs=[]
    for dimension in range(3):
        target=coord.copy()
        target[:,dimension]+=1
        safe=(target<n).all(1)&((target//(n//3))==slots).all(1)
        destination=np.full(len(body),-1)
        destination[safe]=order[tuple(target[safe].T)]
        left=np.flatnonzero(destination>=0)
        pairs.append((left,destination[left]))
    left,right=[np.concatenate(values) for values in zip(*pairs)]
    q=np.arange(len(left))
    gradient=sparse.csr_matrix((np.r_[np.ones(len(q)),-np.ones(len(q))],(np.r_[q,q],np.r_[left,right])),
                               shape=(len(q),len(body)))
    return row,incidence,gradient


def examples(masks):
    distance=np.stack([ndimage.distance_transform_edt(mask) for mask in masks])
    far=1-np.exp(-distance/5)
    y,x=np.indices(masks.shape[1:])/(masks.shape[1]-1)
    quiet = np.array([[.88,1.24,1.17],[.70,1.17,1.35],[1.26,.86,.83]])
    wash = (x*.69+(1-y)*.31)[None,:,:,None]
    hue=quiet[:,None,None,:]*(.72+.28*wash)
    for name,edge,center,saturation in (
        ('uniform',.32,.32,.18),('ink-edge',.15,.44,.73),('soft-shore',.23,.50,.86)):
        brightness=edge+(center-edge)*far
        color=1.+saturation*(hue-1.)*(.22+.78*far[...,None])
        material=brightness[...,None]*color
        yield name,np.where(masks[...,None],material,1.),distance


def optimize_density(body,targets,moves,anchors,out):
    n=targets.shape[-1]
    sample,coefficient,adjacency=inverse_system(body,n,moves,anchors)
    entries=[]
    options=[]
    for name,rgb,dist in examples(targets):
        sample_goal=rgb.reshape(-1,3)[sample]
        boundary=dist.ravel()[sample]<1.45
        weight=np.where(boundary,1.7,1.)
        data=coefficient.multiply(weight[:,None])
        damping=.20
        adj=sparse.vstack((data,.46*adjacency,damping*sparse.eye(len(body))),format='csr')
        rhs=-np.log(np.clip(sample_goal,.015,1))*weight[:,None]
        zeros=np.zeros((adjacency.shape[0],3))
        smooth=np.full((len(body),3),.095)
        composite=np.vstack((rhs,zeros,smooth*damping))
        solutions=[optimize.lsq_linear(adj,composite[:,i],bounds=(.015,2.6),tol=1e-5) for i in range(3)]
        if not all(item.success for item in solutions):
            raise RuntimeError('At least one absorption channel did not converge.')
        strength=np.column_stack([item.x for item in solutions])
        projected=np.exp(-(coefficient@strength))
        error=np.abs(projected-sample_goal)
        report=dict(name=name,train_RGB_MAE=float(error.mean()),transmission_edge_mean=float(projected[boundary].mean()),
                    target_edge_mean=float(sample_goal[boundary].mean()),selected_dark_voxels=int((strength.mean(1)>.45).sum()))
        entries.append(report)
        options.append((name,strength))
        np.save(out/f'{name}-voxel-colors.npy',strength)
    return entries,options


def cubes(points,n,clearance):
    sign=np.array(list(np.ndindex(2,2,2)),dtype=int)*2-1
    tile=(points+n//2)//(n//3)-1
    tags=tile*(n//3)
    extent=(1-clearance/(n//3))*.5
    centers=tags+(points-tags)*(1-clearance/(n//3))
    corners=centers[:,None,:]+sign[None]*extent
    faces=[]
    for axis in range(3):
        a,b=(axis+1)%3,(axis+2)%3
        for side in (-1,1):
            ids=[np.flatnonzero((sign[:,axis]==side)&(sign[:,a]==da)&(sign[:,b]==db))[0]
                 for da,db in ((-1,-1),(1,-1),(1,1),(-1,1))]
            loops=np.array([ids[:3],[ids[0],ids[2],ids[3]]])
            if side<0:
                loops=loops[:,[0,2,1]]
            faces.append(loops)
    triangles=np.concatenate(faces)
    packed=(np.arange(len(points))[:,None,None]*8+triangles[None]).reshape(-1,3)
    return corners,tags,packed


def paint(scene,faces,normals,texture,geo,triangles,colors):
    positions=faces.reshape(-1,3)
    light_map=scene.light_coordinates(positions)
    light,_=e04.rasterize(light_map,scene.tri,scene.light_size,scene.light_size)
    coarse=scene.light_coordinates(geo.reshape(-1,3))
    length=thickness(coarse,triangles,np.zeros(len(triangles),dtype=bool),scene.light_size,
                     weights=np.repeat(colors.astype(np.float32),12,axis=0)).clip(0)
    sunlight=np.exp(-length)
    blurred=ndimage.gaussian_filter(sunlight,(scene.penumbra*scene.light_step,scene.penumbra*scene.light_step,0),
                                    truncate=2.5)
    light_received=blurred[scene.rows,scene.cols]
    image=texture.copy()
    ambient=scene.ambient[scene.receives_shadow]
    image[scene.receives_shadow]=np.clip(ambient+(image[scene.receives_shadow].astype(float)-ambient)*light_received,0,255)
    camera=scene.view_coordinates(positions)
    depth,hit=e04.rasterize(camera,scene.tri,scene.width,scene.height)
    opaque=depth<scene.canvas_depth
    image[opaque]=scene.shade_satin(normals,camera,hit,opaque,depth,light)
    picture=scene.scatter_beam(image,light,np.minimum(depth,scene.canvas_depth))
    return Image.fromarray(picture).resize(scene.size,Image.Resampling.BOX)


def study(model,framing,out,size):
    info,stage,tags,shadows,_=load_model(model,.095,size,2,.78,'gallery',signed=True,penumbra=.29,
                                       tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=framing)
    n=stage.n
    stage.environment='indigo'
    stage.prepare_canvas()
    stage.prepare_satin()
    out.mkdir(parents=True,exist_ok=True)
    with np.load(model) as data:
        body=data['points']
    reports,colors=optimize_density(body,shadows,info['moves'],info['checkpoints'],out)
    blocks,block_tags,triangles=cubes(body,n,.095)
    faces,normals=stage.faces,stage.normal
    sheet=Image.new('RGB',(len(colors)*432,3*267+23),'#1b2432')
    captions=ImageDraw.Draw(sheet)
    for j,(name,_) in enumerate(colors):
        captions.text((7+j*432,8),name,fill='#eed9b4')
    for state in range(len(info['moves'])+1):
        if state in info['checkpoints']:
            row=info['checkpoints'].index(state)
            for index,(name,optical) in enumerate(colors):
                image=paint(stage,faces,normals,stage.background,blocks,triangles,optical)
                image.save(out/f'{name}-{state}.png')
                sheet.paste(image.resize((424,238),Image.Resampling.LANCZOS),(index*432+4,row*267+24))
        if state!=len(info['moves']):
            axis,layer,sign=info['moves'][state]
            selected=layer_mask(tags,n,axis,layer)
            turn=sign*np.pi/2
            faces,normals=transform(faces,normals,selected,axis,turn)
            tags[selected]=np.rint(rotate(tags[selected],axis,turn)).astype(tags.dtype)
            layer_selected=layer_mask(block_tags,n,axis,layer)
            blocks[layer_selected]=rotate(blocks[layer_selected].reshape(-1,3),axis,turn).reshape(-1,8,3)
            block_tags[layer_selected]=np.rint(rotate(block_tags[layer_selected],axis,turn)).astype(block_tags.dtype)
    sheet.save(out/'gradient-materials.jpg',quality=93)
    (out/'report.json').write_text(json.dumps(dict(voxel_refractive_material=False,path_integrated_per_voxel=True,
                                                  normalized_coarse_fit=reports,physical_poses=len(shadows)),indent=2),
                                   encoding='utf-8')
    print(json.dumps(reports),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('framing',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--size',type=int,nargs=2,default=(1024,576))
    a=p.parse_args()
    study(a.model,a.framing,a.out,tuple(a.size))
