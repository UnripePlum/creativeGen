"""Cut light channels through the same rigid 3×3×3 puzzle across three poses."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from adaptive_motion import TILT
from cinematic_take import keys, place, rigid_frame
from reef_porous_start import rays
from render import load_model, transform
from search import lattice, layer_mask, poses, rotate


def aperture_choices(targets,n,widths=(.75,.70,.65),shifts=(0,-4,-2,2,4)):
    result=[]
    for mask in targets:
        yy,xx=np.nonzero(mask)
        crop=Image.fromarray(np.uint8(mask[yy.min():yy.max()+1,xx.min():xx.max()+1])*255)
        options=[]
        for width in widths:
            scale=min(width*n/crop.width,width*n/crop.height)
            size=(round(scale*crop.width),round(scale*crop.height))
            icon=np.asarray(crop.resize(size,Image.Resampling.LANCZOS))>=105
            for dy,dx in product(shifts,repeat=2):
                y=int(np.clip((n-size[1])//2+dy,0,n-size[1]))
                x=int(np.clip((n-size[0])//2+dx,0,n-size[0]))
                passage=np.zeros((n,n),dtype=bool)
                passage[y:y+size[1],x:x+size[0]]=icon
                options.append(passage)
        result.append(options)
    return result


def fit_apertures(targets, stages, n, round_indices=(), widths=(.75,.70,.65), shifts=(0,-4,-2,2,4), seeds=None,
                 dark_disk=None, locked=None):
    options=aperture_choices(targets,n,widths=widths,shifts=shifts)
    locked=locked or {}
    for index,mask in locked.items():
        if mask.shape != (n,n):
            raise ValueError('Locked apertures must match the carving grid')
        options[index]=[mask.astype(bool)]
    disks={i:[ndimage.binary_fill_holes(mask).ravel() for mask in options[i]] for i in round_indices}
    yx=[rays(points,n) for points in stages]
    locations=[y*n+x for y,x in yx]
    visible=np.zeros((n,n),dtype=bool)
    visible[4:-4,4:-4]=True
    if dark_disk is not None:
        y,x=np.indices((n,n))-n//2
        visible &= np.hypot(x,y)<=dark_disk*n
    visible=visible.ravel()

    def merit(choice):
        masks=[pool[i].ravel() for pool,i in zip(options,choice)]
        allowed=~np.logical_or.reduce([mask[loc] for mask,loc in zip(masks,locations)])
        values=[]
        for i,(goal,loc) in enumerate(zip(masks,locations)):
            cast=(np.bincount(loc[allowed],minlength=n*n)==0)&visible
            match=(cast&goal).sum()/((cast|goal)&visible).sum()
            if i in locked:
                match-=1.65*(cast&~goal).sum()/max(1,(goal&visible).sum())
            if i in disks:
                disk=disks[i][choice[i]]
                exterior=(cast&~disk).sum()/max(1,(disk&visible).sum())
                details=disk&~goal&visible
                missing=(cast&details).sum()/max(1,details.sum())
                match-=.65*exterior+.70*missing
            values.append(match)
        return .62*min(values)+.38*np.mean(values)+.10*np.mean([mask.sum()/n**2 for mask in masks])

    finalists=[]
    starting=seeds if seeds is not None else ([0]*len(targets),[len(shifts)**2]*len(targets))
    for choice in starting:
        choice=[min(index,len(pool)-1) for index,pool in zip(choice,options)]
        for _ in range(2):
            for i,pool in enumerate(options):
                candidates=[choice[:i]+[index]+choice[i+1:] for index in range(len(pool))]
                choice=max(candidates,key=merit)
        finalists.append(choice)
    return np.stack([pool[i] for pool,i in zip(options,max(finalists,key=merit))])


def pick_connected(points,n):
    body=np.zeros((n,n,n),dtype=bool)
    body[tuple((points+n//2).T)]=True
    step=n//3
    for x,y,z in product(range(0,n,step),repeat=3):
        cube=np.s_[x:x+step,y:y+step,z:z+step]
        parts,count=ndimage.label(body[cube])
        if count:
            sizes=np.bincount(parts.ravel())
            sizes[0]=0
            body[cube]=parts==sizes.argmax()
    return np.column_stack(np.nonzero(body)).astype(np.int16)-n//2


def keep_markings(world, stock, stages, targets, n, round_indices, mass_weight=.012,
                  protect_indices=()):
    """Choose one connected piece region per slot while protecting the optical markings."""
    weights=(~targets).astype(float)
    for i in round_indices:
        disk=ndimage.binary_fill_holes(targets[i])
        weights[i,disk&~targets[i]]=13.
        weights[i,ndimage.binary_dilation(disk,iterations=3)&~disk]=2.4
    for i in protect_indices:
        nearby=ndimage.binary_dilation(targets[i],iterations=8)&~targets[i]
        weights[i,nearby]=15.
    weights=weights.ravel()
    contributions=[]
    for i,points in enumerate(stages):
        y,x=rays(points,n)
        contributions.append(i*n*n+y*n+x)
    contributions=np.stack(contributions)
    size=n//3
    available=stock.reshape((n,n,n))
    indices=np.arange(len(world)).reshape((n,n,n))
    blocks=[]
    for x,y,z in product(range(0,n,size),repeat=3):
        cell=np.s_[x:x+size,y:y+size,z:z+size]
        labels,count=ndimage.label(available[cell])
        options=[]
        for group in range(1,count+1):
            members=indices[cell][labels==group]
            if len(members)<3 and count>1:
                continue
            support=np.unique(contributions[:,members])
            options.append((members,support))
        if not options:
            raise RuntimeError('A sports cube slot has no connected stock')
        blocks.append(options)

    def improve(choices, order):
        coverage=np.zeros(len(weights),dtype=np.uint16)
        for options,i in zip(blocks,choices):
            coverage[options[i][1]]+=1
        for _ in range(5):
            changed=0
            for b in order:
                opts=blocks[b]
                old=choices[b]
                coverage[opts[old][1]]-=1
                fresh=coverage==0
                chosen=max(range(len(opts)),key=lambda i:weights[opts[i][1]][fresh[opts[i][1]]].sum()+mass_weight*len(opts[i][0]))
                coverage[opts[chosen][1]]+=1
                choices[b]=chosen
                changed+=chosen!=old
            if not changed:
                break
        mass=sum(len(block[i][0]) for block,i in zip(blocks,choices))
        return weights[coverage>0].sum()+mass_weight*mass,choices

    rng=np.random.default_rng(556)
    largest=[max(range(len(block)),key=lambda i:len(block[i][0])) for block in blocks]
    trials=[]
    for _ in range(7):
        trials.append(improve(largest.copy(),rng.permutation(len(blocks))))
    _,winners=max(trials,key=lambda trial:trial[0])
    return world[np.concatenate([block[i][0] for block,i in zip(blocks,winners)])]


def projected(points,n):
    image=np.zeros((n,n),dtype=bool)
    image[rays(points,n)]=True
    return image


def run(model,camera,out):
    underlying=json.loads(model.with_suffix('.json').read_bytes())
    n=underlying.get('grid_size',45)
    if n<9 or n%6!=3:
        raise ValueError('The carving grid needs an odd side divisible by three')
    with np.load(model) as saved:
        targets=saved['targets']
        opening=saved.get('opening_target')
        locked=dict(zip(underlying.get('locked_aperture_indices',()),saved.get('locked_apertures',())))
    recipe,checkpoints=underlying['moves'],underlying['checkpoints']
    world=lattice(n)
    moved=poses(world,n,recipe)
    named_poses=[0,*checkpoints] if opening is not None else checkpoints
    reference=np.concatenate((opening[None],targets)) if opening is not None else targets
    plan=underlying.get('motion_plan',dict(turn_groups=[1,2,1,1,1,2],frame_budget=[12,15,15,14,14,25],
                         hold_frames=[29,0,0,18,0,0,18,0,24],arrival_frames=0,static_camera=True))
    initial=np.asarray(plan.get('opening_rigid',np.zeros(6)),dtype=float)
    disk=plan.get('fixed_light_disk')
    projections=[rigid_frame(moved[pose],None,None,initial,n)[0] if pose==0 else moved[pose]
                 for pose in named_poses]
    light=fit_apertures(reference,projections,n,
                       underlying.get('round_indices',()),underlying.get('aperture_widths',(.75,.70,.65)),
                       underlying.get('aperture_shifts',(0,-4,-2,2,4)),underlying.get('aperture_seeds'),
                       dark_disk=disk[1] if disk else None,locked=locked)
    stock=np.ones(len(world),dtype=bool)
    slope=np.tan(np.deg2rad(TILT))
    for coordinates,cut in zip(projections,light):
        src=coordinates[:,[0,2]]-coordinates[:,1,None]*slope
        # Clearance along the actual rays prevents the textured rim from filling the opening.
        field=ndimage.distance_transform_edt(~cut)-ndimage.distance_transform_edt(cut)
        d=ndimage.map_coordinates(field,(n//2-src[:,1],n//2+src[:,0]),order=1,mode='nearest')
        permitted=d>.08
        if disk:
            permitted |= np.linalg.norm(src,axis=1)>(disk[1]*n+1.)
        stock &= permitted
    round_indices=underlying.get('round_indices',())
    if round_indices:
        points=keep_markings(world,stock,projections,light,n,round_indices,
                            underlying.get('piece_mass_weight',.012),tuple(locked))
    else:
        points=pick_connected(world[stock],n)
    subjects=underlying.get('subjects',['boat','wave','whale'])
    spec=dict(n=n,moves=recipe,checkpoints=checkpoints,subjects=subjects,
              model='same opaque cubies; spectators see the light that passes through the carving')
    out.mkdir(exist_ok=True,parents=True)
    destination=out/'cut-cube.npz'
    path=poses(points,n,recipe)
    shadows=np.stack([projected(path[i],n) for i in checkpoints])
    destination.with_suffix('.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    target_data=dict(targets=~light[-len(checkpoints):])
    if opening is not None:
        target_data['opening_target']=~light[0]
    np.savez_compressed(destination,points=points,shadows=shadows,**target_data)
    framing=json.loads(camera.read_bytes())
    framing.update(azimuth=-38,elevation=19,center_x_widths=.57,wall_widths=2.02,
                   center_z_widths=.095,view_height_widths=2.07)
    framing.update(underlying.get('framing_overrides',{}))
    shot_camera=out/'frame.json'
    shot_camera.write_text(json.dumps(framing,indent=2),encoding='utf-8')
    info,scene,tags,_,_=load_model(destination,.10,(560,360),1,.76,'gallery',signed=True,
                                   penumbra=.13,tilt=TILT,protect_thin=True,soft_normals=True,
                                   framing=shot_camera,cavity_strength=.45)
    scene.environment='patina'
    scene.key_disk=disk
    scene.muted_body=plan.get('muted_body',False)
    scene.prepare_satin()
    view=keys(framing)
    place(scene,view)
    mesh,normal=scene.faces,scene.normal
    scenes=[]
    fits=[]
    opening_fit=None
    for i in range(len(recipe)+1):
        if i==0 or i in checkpoints:
            body,direction,_=rigid_frame(mesh,normal,None,initial,n) if i==0 else (mesh,normal,None)
            image=scene.render(body,direction)
            name=('opening' if i==0 else spec['subjects'][checkpoints.index(i)])
            image.save(out/f'{name}.png')
            scenes.append((underlying.get('opening_subject',name) if i==0 else name,image))
            if i in named_poses:
                lit=~scene.wall_mask()
                intended=light[named_poses.index(i)]
                safe=np.zeros(intended.shape,dtype=bool)
                safe[4:-4,4:-4]=True
                match=float((lit&intended&safe).sum()/((lit|intended)&safe).sum())
                if i==0:
                    opening_fit=match
                else:
                    fits.append(match)
        if i<len(recipe):
            axis,slab,sign=recipe[i]
            active=layer_mask(tags,n,axis,slab)
            mesh,normal=transform(mesh,normal,active,axis,sign*np.pi/2)
            tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    hero=keys(framing)
    hero[:5]=[-41,24,.015,.015,1.60]
    place(scene,hero)
    scene.render(scene.faces,scene.normal).save(out/'body-detail.png')
    board=Image.new('RGB',(1120,768),'#162527')
    labels=ImageDraw.Draw(board)
    font=ImageFont.truetype('segoeui.ttf',18)
    for i,(name,image) in enumerate(scenes):
        x,y=i%2*560,i//2*384
        labels.text((x+12,y+1),name.replace('-',' ').capitalize(),font=font,fill='#f3e6c9')
        board.paste(image,(x,y+24))
    board.save(out/'opening-and-figures.jpg',quality=94)
    stats=dict(voxels=len(points),pieces=len(np.unique((points+n//2)//(n//3),axis=0)),
               solid_fraction=len(points)/len(world),wall_light_iou=fits)
    if opening_fit is not None:
        stats['opening_light_iou']=opening_fit
    (out/'check.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(stats,flush=True)
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','camera','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.model,args.camera,args.out)
