"""Retain opaque cubical ridges on Reef pieces under a single fixed light window."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from cinematic_take import ease,keys,place
from guarded_surface import photograph
from refine_parts import label_parts
from render import load_model,transform
from search import depth_audit,layer_mask,lattice,metrics,poses,project,rotate


WINDOW=((27.7,27.4),(31.5,31.0))
SWEEP_TURNS=(
    (1,(-1,0),(-8.,-12.),(6.,9.)),
    (1,(-1,1),(-12.,-7.),(6.,4.)),
    (1,(-1,0),(8.,12.),(-7.,-10.)),
)


def in_window(points,margin=0):
    slopes=np.tan(np.deg2rad((.65,.55)))
    xz=points[:,[0,2]]-points[:,1,None]*slopes
    return (np.abs(xz)<np.asarray(WINDOW[1])+margin).all(axis=1)


def ray_sample(points,n):
    slopes=np.tan(np.deg2rad((.65,.55)))
    x,z=np.rint(points[:,[0,2]]-points[:,1,None]*slopes).astype(int).T
    return np.clip(n//2-z,0,n-1),np.clip(n//2+x,0,n-1)


def shape_sweep(points,n,axis,layers,angles):
    changed=points.astype(float)
    for layer,angle in zip(layers,angles):
        active=layer_mask(points,n,axis,layer)
        changed[active]=rotate(points[active],axis,np.deg2rad(angle))
    return changed


def porous_stock(original,n,moves,checks,opening,style):
    world=lattice(n)
    original_course=poses(original,n,moves)
    all_course=poses(world,n,moves)
    safe=np.ones(len(world),dtype=bool)
    for i,(axis,layers,first,second) in zip(checks,SWEEP_TURNS):
        old=original_course[i]
        full=all_course[i]
        for degrees in (np.zeros(2),np.array(first)*.38,np.array(first)*.68,first,
                        np.array(second)*.48,second):
            indices=np.flatnonzero(safe)
            present=shape_sweep(full[indices],n,axis,layers,degrees)
            source=shape_sweep(old,n,axis,layers,degrees)
            dark=np.zeros((n,n),dtype=bool)
            dark[ray_sample(source,n)]=True
            allowed=ndimage.binary_closing(dark)|dark
            if style:
                allowed=ndimage.binary_dilation(allowed)
            safe[indices]=~in_window(present,margin=-.3)|allowed[ray_sample(present,n)]
    rest_world=world[safe]
    posed=poses(rest_world,n,opening)[-1]
    x,y,z=posed.T
    shell=np.max(np.abs(posed),axis=1)
    hollows=(np.sin(.174*x+.07*z)*np.cos(.248*y-.06*x)
             +np.sin(.244*z+.135*y)*np.cos(.185*x+.156*y))
    edges=np.sort(np.abs(posed),axis=1)[:,1]
    thick=(shell>21.0)&(hollows+.025*(edges-20)>(.16 if style else .35))
    candidate=rest_world[thick]
    value=np.zeros((n,)*3,dtype=np.uint8)
    value[tuple((candidate+n//2).T)]=1
    value[tuple((original+n//2).T)]=2
    step=n//3
    retained=[]
    for x in range(0,n,step):
        for y in range(0,n,step):
            for z in range(0,n,step):
                local=value[x:x+step,y:y+step,z:z+step]
                labels,count=ndimage.label(local>0)
                mass=np.bincount(labels.ravel(),minlength=count+1)
                original_ids=np.unique(labels[local==2])
                large=mass>=max(72,.3*mass[1:].max(initial=0))
                large[0]=False
                keep=large[labels]|np.isin(labels,original_ids)
                retained.append(np.column_stack(np.nonzero(keep))+[x-n//2,y-n//2,z-n//2])
    return np.concatenate(retained)


def retained_ridges(world,n,roughness,opening,rest,checkpoints):
    x,y,z=world.T
    distances=(n/2)-np.sort(np.abs(world),axis=1)
    inner=distances[:,1]
    outside=distances[:,2]
    length=np.choose(np.argmin(np.abs(world),axis=1),(x,y,z))
    bands=.85*np.sin(.223*x+.181*y+.312*z)+.6*np.sin(.61*length)
    edge_mask=(outside<4.65+roughness*bands)&(inner<5.0+roughness*bands)
    holes=(np.abs(length)<24)&(np.sin(length*.43+np.sign(x)*1.4+np.sign(z)*2.1)>0.72)
    if roughness>1:
        edge_mask &= ~(holes&(inner>2.3))
    stock=world[edge_mask]
    from_opening=poses(stock,n,opening)[-1]
    travel=poses(from_opening,n,rest)
    legal=np.ones(len(stock),dtype=bool)
    for at,(axis,layers,first,second) in zip(checkpoints,SWEEP_TURNS):
        initial=travel[at]
        legal &= ~in_window(initial,margin=-.2)
        selected=[layer_mask(initial,n,axis,layer) for layer in layers]
        for swing in (first,second):
            for scale in (.27,.55,.82,1.):
                present=initial.astype(float)
                for take,a in zip(selected,swing):
                    present[take]=rotate(initial[take],axis,np.deg2rad(a*scale))
                legal &= ~in_window(present,margin=-.4)
    return from_opening[legal]


def save_variant(original,spec,stock,into,out):
    n=spec['n']
    points=np.unique(np.concatenate((original,stock)),axis=0).astype(np.int16)
    path=poses(points,n,spec['moves'])
    named=np.stack([project(path[i],n) for i in spec['checkpoints']])
    depths,stats=depth_audit(points,n)
    fitted=dict(spec,retained_ridges=len(points)-len(original),depth_states=stats,
                cube_sections=len(np.unique((points+n//2)//(n//3),axis=0)),
                volume_components=len(label_parts(points,n)))
    out.with_suffix('.json').write_text(json.dumps(fitted,indent=2),encoding='utf-8')
    np.savez_compressed(out,points=points,targets=into,shadows=named,depth_shadows=depths)
    return fitted


def look(model,opening,camera,window,captured):
    spec,scene,tags,_,target=load_model(model,.055,(500,281),1,.62,'gallery',signed=True,
                        tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=camera,
                        cavity_strength=.48)
    scene.environment='patina'
    scene.key_window=window
    scene.prepare_satin()
    values=keys(json.loads(camera.read_bytes()))
    intro=values.copy()
    intro[:2]=[-41,19]
    intro[2:5]=[.39,-.065,1.50]
    place(scene,intro)
    face,normal,centers=scene.faces,scene.normal,tags.copy()
    for axis,layer,sign in opening:
        moving=layer_mask(centers,scene.n,axis,layer)
        face,normal=transform(face,normal,moving,axis,sign*np.pi/2)
        centers[moving]=np.rint(rotate(centers[moving],axis,sign*np.pi/2)).astype(centers.dtype)
    first=scene.render(face,normal)
    first.save(captured,quality=95)
    place(scene,values)
    return first,photograph(scene,scene.faces,scene.normal,tags,spec,target)


def trial(model,camera,out,blocked):
    meta=json.loads(model.with_suffix('.json').read_bytes())
    n=meta['n']
    world=lattice(n)
    with np.load(model) as save:
        original,targets=save['points'],save['targets']
    opening=meta['porous_opening']['opening_route']
    reverse=[(axis,layer,-sign) for axis,layer,sign in reversed(opening)]
    out.mkdir(parents=True,exist_ok=True)
    entries=[('Previous Reef',model)]
    profiles=(('close',False),('broader',True)) if blocked else (('angular',.65),('porous',1.7))
    for label,rough in profiles:
        if blocked:
            additions=porous_stock(original,n,meta['moves'],meta['checkpoints'],opening,rough)
        else:
            additions=retained_ridges(world,n,rough,reverse,meta['moves'],meta['checkpoints'])
        output=out/label
        details=save_variant(original,meta,additions,targets,output)
        entries.append((label,output.with_suffix('.npz')))
        print(label,details['retained_ridges'],details['cube_sections'],details['volume_components'],flush=True)
    canvas=Image.new('RGB',(1500,306*len(entries)),'#142529')
    draw=ImageDraw.Draw(canvas)
    measures=[]
    for i,(label,piece) in enumerate(entries):
        first,seen=look(piece,opening,camera,WINDOW,out/f'{label}-opening.jpg')
        for j,photo in enumerate((first,seen[0][0],seen[2][0])):
            canvas.paste(photo,(j*500,i*306+22))
        draw.text((12,i*306+5),label+'   start / sailboat / whale',fill='#ece1cb')
        with np.load(piece) as archive:
            targets=archive['targets']
        size=seen[0][1].shape[0]
        step=8 if n>51 else 10
        base=-.86*n
        sample=np.rint((np.arange(n)-n//2-base)*step).astype(int).clip(0,size-1)
        center=np.indices((n,n))-n//2
        illuminated=(abs(center[0])<WINDOW[1][1])&(abs(center[1])<WINDOW[1][0])
        raw=np.stack([s[1][np.ix_(sample,sample)] for s in seen])
        measures.append(dict(shape=label,raw_wall_iou=[r[-1] for r in seen],
                             lit_wall_iou=metrics(raw&illuminated,targets&illuminated).tolist()))
    canvas.save(out/'opening-window.jpg',quality=95)
    (out/'window-comparison.json').write_text(json.dumps(measures,indent=2),encoding='utf-8')


def prepare_film(model,macro,camera,out,window):
    meta=json.loads(model.with_suffix('.json').read_bytes())
    n=meta['n']
    opening=meta['porous_opening']['opening_route']
    reverse=[(axis,layer,-sign) for axis,layer,sign in reversed(opening)]
    with np.load(model) as saved:
        asset={key:saved[key] for key in saved.files}
    original=asset['points'].copy()
    asset['points']=poses(original,n,opening)[-1]
    asset['depth_shadows'],depth=depth_audit(asset['points'],n)
    moves=reverse+meta['moves']
    stages=[k+len(reverse) for k in meta['checkpoints']]
    placed=poses(asset['points'],n,moves)
    prior=poses(original,n,meta['moves'])
    for a,b in zip(meta['checkpoints'],stages):
        np.testing.assert_array_equal(prior[a],placed[b])
    out.mkdir(parents=True,exist_ok=True)
    target=out/'reef.npz'
    np.savez_compressed(target,**asset)
    target.with_suffix('.json').write_text(json.dumps(dict(meta,moves=moves,checkpoints=stages,depth_states=depth),
                                       indent=2),encoding='utf-8')
    plan=json.loads(macro.read_bytes())
    # The three opening turns here use a single top layer followed by parallel outer layers.
    length= len(reverse)
    paired=length==3 and reverse[1][0]==reverse[2][0] and reverse[1][1]!=reverse[2][1]
    groups=[1,2] if paired else [1]*length
    budget=[19,24] if paired else [18]*length
    holds=[0]*(len(moves)+1)
    holds[0]=18
    for j,count in zip(stages,(13,9,18)):
        holds[j]=count
    timings=[]
    for pose,(axis,zones,first,second) in zip(stages,SWEEP_TURNS):
        angles=np.array((np.zeros(2),first,second,np.zeros(2)))/90
        signs=[(axis,slot,1) for slot in zones]
        moves_here=[]
        for a,b,d in zip(angles,angles[1:],(14,21,13)):
            t=ease(np.linspace(0,1,d+1)[1:])[:,None]
            moves_here.extend(((1-t)*a+t*b).tolist())
        timings.append(dict(pose=pose,turns=signs,fractions=moves_here))
    angles=[ease(np.linspace(0,1,m+2))[1:-1].tolist() for m in budget]+plan['angles']
    plan.update(turn_groups=groups+plan['turn_groups'],
                frame_budget=budget+plan['frame_budget'],hold_frames=holds,
                angles=angles,gestures=timings,fixed_light_window=window)
    base=json.loads(camera.read_bytes())
    base.update(azimuth=-41,elevation=15,center_x_widths=.40,center_z_widths=-.05,view_height_widths=1.55)
    (out/'frame.json').write_text(json.dumps(base,indent=2),encoding='utf-8')
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('model','camera','out'):
        cli.add_argument(key,type=Path)
    cli.add_argument('--plan',type=Path,metavar='MACRO_PLAN')
    cli.add_argument('--porous-body',action='store_true')
    cli.add_argument('--round-light',action='store_true')
    args=cli.parse_args()
    if args.plan:
        prepare_film(args.model,args.plan,args.camera,args.out,None if args.round_light else WINDOW)
    else:
        trial(args.model,args.camera,args.out,args.porous_body)

