"""Combine three unlike SDXL stencils into a rotating sculpture of full curved solids."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

from current_study import BITS,CAMERA,STATES,TILT,exact,layout_counts
from garden import stencil
from rear_fan import rotate_all,topology
from search import depth_audit
from swept_currents import lift_field,smooth_union


COARSE=49
CONTOUR=129
PARTS=('sweep','kite','seed')


@dataclass(frozen=True)
class Cutout:
    source: Path
    profile: np.ndarray
    anchor: tuple
    radius: float
    angle: float
    scale: float


def distance(mask):
    inside=ndimage.distance_transform_edt(mask)
    outside=ndimage.distance_transform_edt(~mask)
    return inside-outside-np.where(mask,.5,-.5)


def clean_contour(shape,role):
    if role==2:
        filled=ndimage.binary_fill_holes(shape)
        labels,num=ndimage.label(filled&~shape)
        if not num:
            return None
        scale=np.bincount(labels.ravel())
        scale[0]=0
        opening=labels==int(np.argmax(scale))
        if opening.sum()<.075*shape.sum():
            return None
        smooth=ndimage.gaussian_filter(filled.astype(np.float32),1.55)>.49
        inset=ndimage.gaussian_filter(opening.astype(np.float32),2.75)>.54
        return smooth&~inset
    axis=np.arange(-3,4)
    disk=axis[:,None]**2+axis[None,:]**2<=9
    thick=ndimage.binary_opening(shape,disk)
    thick=ndimage.binary_closing(thick,disk)
    parts,count=ndimage.label(thick,np.ones((3,3),dtype=bool))
    if not count:
        return None
    populations=np.bincount(parts.ravel())
    populations[0]=0
    main=parts==int(np.argmax(populations))
    if main.sum()<.52*shape.sum():
        return None
    contour=np.column_stack(np.nonzero(main))
    rim=ConvexHull(contour)
    compact=min(1.,main.sum()/max(1,rim.volume+.5*rim.area))
    holes=ndimage.binary_fill_holes(main)&~main
    if role==1:
        # A sail should have a visible mass and a broad continuous outline.
        if compact<.58 or holes.sum()>.045*main.sum():
            return None
        smooth=ndimage.gaussian_filter(main.astype(np.float32),1.85)>.40
        return ndimage.binary_fill_holes(smooth)
    if role==0:
        if not .24<compact<.85 or holes.sum()>.22*main.sum():
            return None
        return ndimage.gaussian_filter(main.astype(np.float32),1.8)>.44
    raise ValueError('Contour type must identify one of the three depth layers.')


def cutouts(files,role,clean):
    options=[]
    for file in files:
        mask=stencil(file,CONTOUR,.91,.48)
        if mask is None:
            continue
        groups,count=ndimage.label(mask,structure=np.ones((3,3),dtype=bool))
        if not count:
            continue
        sizes=np.bincount(groups.ravel())
        sizes[0]=0
        mark=int(np.argmax(sizes))
        shape=groups==mark
        if shape.sum()<.86*mask.sum():
            continue
        if clean:
            shape=clean_contour(shape,role)
            if shape is None:
                continue
        profile=ndimage.gaussian_filter(distance(shape),.64)
        holes=ndimage.binary_fill_holes(shape)&~shape
        if role==2 and holes.sum()<.052*shape.sum():
            continue
        points=np.column_stack(np.nonzero(shape))
        occupied=points[profile[shape]>2.6]
        if not len(occupied):
            continue
        _,vectors=np.linalg.eigh(np.cov(points.T))
        direction=vectors[:,-1]
        rank=occupied@direction
        for position in (.22,.50,.78):
            center=(occupied[np.argmin(abs(rank-np.quantile(rank,position)))])
            radius=np.linalg.norm(points-center,axis=1).max()
            for angle in (-.74,.02,.85):
                for scale in (.36,.425):
                    options.append(Cutout(file,profile,tuple(center.tolist()),float(radius),angle,scale))
    if not options:
        raise ValueError(f'No generated stencil met the geometric criteria for {PARTS[role]}.')
    return options


def outline(cutout,x,z,n):
    c,s=np.cos(cutout.angle),np.sin(cutout.angle)
    local_x=x*c+z*s
    local_z=-x*s+z*c
    scaling=cutout.radius/(cutout.scale*n)
    row=cutout.anchor[0]-local_z*scaling
    col=cutout.anchor[1]+local_x*scaling
    sampled=ndimage.map_coordinates(cutout.profile,np.stack((row,col)),order=1,mode='constant',cval=-32.)/scaling
    hub=.066*n-np.hypot(x,z)
    return smooth_union(sampled,hub,.64)


def normalized(mask,size=23):
    coords=np.argwhere(mask)
    start,stop=coords.min(axis=0),coords.max(axis=0)+1
    crop=Image.fromarray(mask[start[0]:stop[0],start[1]:stop[1]])
    dimensions=tuple(max(1,int(round((size-1)*side/max(crop.size)))) for side in crop.size)
    raw=np.asarray(crop.convert('L').resize(dimensions,Image.Resampling.LANCZOS))>127
    canvas=np.zeros((size,size),dtype=bool)
    y,x=(np.array(canvas.shape)-raw.shape)//2
    canvas[y:y+raw.shape[0],x:x+raw.shape[1]]=raw
    return canvas


def variation(masks):
    clipped=np.stack([normalized(mask) for mask in masks])
    compare=np.packbits(clipped.reshape(64,-1),axis=1)
    best_rotation=np.zeros((64,64),dtype=np.float32)
    for turns in range(4):
        rotated=np.packbits(np.rot90(clipped,turns,axes=(1,2)).reshape(64,-1),axis=1)
        both=BITS[compare[:,None]&rotated[None]].sum(axis=2)
        either=BITS[compare[:,None]|rotated[None]].sum(axis=2)
        np.maximum(best_rotation,both/either.clip(1),out=best_rotation)
    phases=(STATES[:,None]-STATES[None])%4
    equivalent=(phases==phases[...,0,None]).all(axis=-1)
    nearest=np.where(equivalent,0.,best_rotation).max(axis=1)
    property_=np.array([topology(mask) for mask in masks])
    ring=property_[:,0]
    ratios=property_[:,1]
    density=np.array([mask.mean() for mask in clipped])
    return dict(mean_nearest_nonrotation_iou=float(nearest.mean()),bounded_bright_range=[float(ring.min()),float(ring.max())],
                elongated_ratio_range=[float(ratios.min()),float(ratios.max())],shape_density_std=float(density.std()),
                poses_with_large_opening=int((ring>.08).sum()))


def look(raw,counts,seed,clean=False):
    rng=np.random.default_rng(seed)
    row,col=np.indices((COARSE,COARSE),dtype=np.float32)-COARSE//2
    tilt=np.tan(np.deg2rad(TILT))
    pools=[cutouts(sorted(raw.glob(f'{item}-*.png')),layer,clean) for layer,item in enumerate(PARTS)]
    print('Eligible source placements',*[len(choices) for choices in pools],flush=True)
    volumes=[]
    for level,pool in enumerate(pools):
        offset=(1-level)*COARSE*tilt/3
        volumes.append(np.stack([rotate_all(outline(choice,col,-row,COARSE)>.00731,(offset[1],offset[0])) for choice in pool]))
    bitforms=[np.packbits(mat.reshape(mat.shape[:2]+(-1,)),axis=2) for mat in volumes]
    stack=[]
    for j in range(0,counts,32):
        count=min(32,counts-j)
        ids=np.stack([rng.integers(len(group),size=count) for group in pools],axis=1)
        changed,private,overlap,area=layout_counts(count,COARSE,[arr[ids[:,i]] for i,arr in enumerate(bitforms)])
        min_by_layer=changed.min(axis=2)
        sharing=overlap.mean(1)
        floor=min_by_layer.min(1)
        score=(2.02*floor+.42*min_by_layer.mean(1)+1.22*private.min(axis=(1,2))
               -.48*abs(sharing-.28)-.55*abs(area.mean(1)-.22)-.38*np.maximum(area.max(1)-.30,0.))
        for k in np.argsort(score)[-5:]:
            if floor[k]<.13:
                continue
            stack.append((float(score[k]),tuple(ids[k]),min_by_layer[k].tolist()))
        stack=sorted(set((mark,ids,tuple(shifts)) for mark,ids,shifts in stack),reverse=True)[:195]
    proven=[]
    for base,ids,layer_change in stack:
        masks=np.logical_or.reduce([group[key,STATES[:,role]] for role,(group,key) in enumerate(zip(volumes,ids))])
        layers=[pools[i][k] for i,k in enumerate(ids)]
        measures=variation(masks)
        band=measures['bounded_bright_range']
        merit=(.65*base+1.62*(1-measures['mean_nearest_nonrotation_iou'])+1.11*(band[1]-band[0])
               +.37*measures['shape_density_std']+.08*np.ptp(measures['elongated_ratio_range']))
        if band[1]>.15 and band[0]<.025:
            merit+=.07
        measures.update(score=merit,grid_minimum_turn_changes=list(layer_change))
        proven.append((merit,layers,measures))
    proven.sort(key=lambda row:row[0],reverse=True)
    return proven


def model(layers,out,measures,n=87):
    w=n//3
    dimensions=(n,w,n)
    origin=-np.array(dimensions,dtype=np.float32)*.5-1
    axes=[np.arange((span+2)*2+1,dtype=np.float32)*.5+start for span,start in zip(dimensions,origin)]
    x,z=np.meshgrid(axes[0],axes[2],indexing='ij')
    solids=[]
    outlines=[]
    geometry=[]
    inputs=[]
    for i,cutout in enumerate(layers):
        profile=outline(cutout,x,z,n)
        field=lift_field(profile,x,z,axes[1],n,i,1.03,.17,2.09)
        labels,count=ndimage.label(field>.00731)
        sizes=np.bincount(labels.ravel())[1:]
        if count and sizes.max()/max(1,sizes.sum())<.96:
            return False
        if count>1:
            kept=int(np.argmax(sizes))+1
            field[(labels!=0)&(labels!=kept)]=-.05
        solids.append(field)
        locations=np.column_stack(np.nonzero(field[3:-3:2,3:-3:2,3:-3:2]>.00731))
        if not len(locations):
            return False
        geometry.append(locations-np.array(dimensions)//2+[0,(i-1)*w,0])
        outlines.append(profile[3:-3:2,3:-3:2].T[::-1]>.00731)
        inputs.append(dict(file=cutout.source.name,sha256=hashlib.sha256(cutout.source.read_bytes()).hexdigest(),
                           anchor=cutout.anchor,angle=cutout.angle,scale=cutout.scale,
                           held_fine_grid_voxels=int(sizes.max(initial=0)),
                           removed_small_surface_cells=int(sizes.sum()-sizes.max(initial=0))))
    points=np.concatenate(geometry).astype(np.int16)
    depth,summary=depth_audit(points,n)
    moves=[(1,layer,1) for layer in (-1,0,1,-1,1,0,1,-1,0,1,0,-1)]
    poses_=[np.zeros(3,dtype=int)]
    for _,layer,sign in moves:
        current=poses_[-1].copy()
        current[layer+1]=(current[layer+1]+sign)%4
        poses_.append(current)
    stops=[0,2,4,7,9,12]
    walls=np.stack([np.logical_or.reduce([np.rot90(mask,-phase) for mask,phase in zip(outlines,poses_[i])]) for i in stops])
    detail=dict(n=n,moves=moves,checkpoints=stops,labels=['shape']*6,subjects=['sweep','kite','seed'],project='Sigil',
                depth_states=summary,input_stencils=inputs,screen=measures,field_bore=2.09)
    out.with_suffix('.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')
    np.savez_compressed(out,points=points,targets=walls,shadows=walls,depth_shadows=depth,
                        slab_fields=np.stack(solids),arms=np.stack(outlines))
    return True


def picture(layers,asset,out):
    with np.load(asset) as saved:
        widths=saved['arms']
    image=Image.new('RGB',(931,636),'#eee7d5')
    draw=ImageDraw.Draw(image)
    for i,entry in enumerate(layers):
        x=310*i
        source=Image.open(entry.source).convert('RGB')
        source.thumbnail((304,304))
        image.paste(source,(x+2,24))
        work=np.where(widths[i],np.uint8(29),np.uint8(243))
        mask=Image.fromarray(work).resize((304,272),Image.Resampling.LANCZOS)
        image.paste(mask,(x+2,349))
        draw.text((x+15,8),entry.source.stem+' · SDXL',fill='#273237')
        draw.text((x+15,332),'Recentered stencil and hub',fill='#273237')
    image.save(out/'stencils-and-hubs.jpg',quality=93)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--sweeps',type=int,default=18944)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--seed',type=int,default=915047)
    p.add_argument('--clean',action='store_true')
    a=p.parse_args()
    ranked=look(a.raw,a.sweeps,a.seed,a.clean)
    a.out.mkdir(parents=True,exist_ok=True)
    camera=a.out/'camera.json'
    camera.write_text(json.dumps(CAMERA,indent=2),encoding='utf-8')
    created=[]
    families=set()
    for score,picks,metrics in ranked:
        shape=tuple(item.source.stem for item in picks)
        if shape in families:
            continue
        folder=a.out/f'sigil-{len(created)+1}'
        folder.mkdir(exist_ok=True)
        asset=folder/'sigil.npz'
        if not model(picks,asset,metrics):
            continue
        families.add(shape)
        picture(picks,asset,folder)
        exact(asset,camera,folder/'wall',environment='plaster')
        created.append(dict(sources=shape,metrics=metrics))
        if len(created)>=a.keep:
            break
    if not created:
        raise RuntimeError('No generated contour combination kept three connected rotating parts.')
    (a.out/'screen.json').write_text(json.dumps(dict(sweeps=a.sweeps,morphology_filter=a.clean,candidates=created),indent=2),encoding='utf-8')
