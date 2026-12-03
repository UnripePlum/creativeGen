"""Replace one hook with a pierced fan and look for a topology change on the wall."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from current_study import NEXT,STATES,TILT,layout_counts
from render import load_model,transform
from search import depth_audit,layer_mask
from swept_currents import lift_field,smooth_union


def ellipse(x,z,ax,az):
    return min(ax,az)*(1.-np.hypot(x/ax,z/az))


def fan(x,z,n,shape):
    angle,length,span,bend,opening,offset,tail,clip=shape
    u=(x*np.cos(angle)+z*np.sin(angle))/n
    v=(-x*np.sin(angle)+z*np.cos(angle))/n
    curved=v-bend*u*u
    lobe=ellipse(u-.246,curved,length,span)
    tip=clip-u+.35*curved
    rim=np.minimum(lobe,tip)
    opening_at=ellipse(u-.264,curved-offset,opening,.54*span)
    support=ellipse(u-.089,v-.009,.135,.064)
    turn=ellipse(u+.096,v+.32*u+.012,tail,.048)
    raw=smooth_union(rim,support,.022)
    raw=smooth_union(raw,turn,.021)
    raw=smooth_union(raw,.090-np.hypot(u,v),.012)
    return n*np.minimum(raw,-opening_at)


def rotate_all(mask,step):
    return np.stack([ndimage.shift(np.rot90(mask,-phase),step,order=0) for phase in range(4)])


def topology(mask):
    holes=ndimage.binary_fill_holes(mask)&~mask
    groups,count=ndimage.label(holes)
    sizes=np.bincount(groups.ravel())[1:] if count else []
    ratio=max(sizes,default=0)/max(1,mask.sum())
    r,c=np.nonzero(mask)
    geometry=np.linalg.eigvalsh(np.cov(np.stack([r,c])))
    stretch=float(np.sqrt(geometry[1]/max(.01,geometry[0])))
    return float(ratio),stretch


def select(two,n,options,seed):
    random=np.random.default_rng(seed)
    z,x=np.indices((n,n),dtype=np.float32)-n//2
    slope=np.tan(np.deg2rad(TILT))*n/3
    arms=[np.asarray(Image.fromarray(p.astype(np.uint8)*255).resize((n,n),Image.Resampling.LANCZOS))>127 for p in two]
    parts=[rotate_all(arms[0],(slope[1],slope[0])),rotate_all(arms[1],(0,0))]
    fixed=[np.packbits(part.reshape(4,-1),axis=1) for part in parts]
    designs=[]
    for start in range(0,options,32):
        batch=min(32,options-start)
        dials=np.column_stack([random.uniform(*range_,batch) for range_ in
                              ((-np.pi,np.pi),(.156,.204),(.119,.170),(-.85,.61),(.067,.115),
                               (-.018,.025),(.035,.117),(.335,.443))])
        forms=np.stack([fan(x,-z,n,shape)>.0 for shape in dials])
        ridges=np.stack([rotate_all(form,(-slope[1],-slope[0])) for form in forms])
        packed=np.packbits(ridges.reshape(batch,4,-1),axis=-1)
        stack=[np.repeat(ready[None],batch,axis=0) for ready in fixed]+[packed]
        changed,unshared,overlap,area=layout_counts(batch,n,stack)
        merit=(1.24*changed.min(axis=(1,2))+.46*changed[:,2].min(axis=1)+.39*unshared.min(axis=(1,2))
               -.40*abs(area.mean(axis=1)-.225)-.34*abs(overlap.mean(axis=1)-.21))
        for row in np.argsort(merit)[-7:]:
            if ndimage.label(forms[row])[1]!=1:
                continue
            designs.append((float(merit[row]),dials[row],ridges[row],changed[row].min(axis=1).tolist()))
        designs.sort(key=lambda x:x[0],reverse=True)
        designs=designs[:124]
    ranked=[]
    for goal,palette,rear,changes in designs:
        masks=parts[0][STATES[:,0]]|parts[1][STATES[:,1]]|rear[STATES[:,2]]
        attributes=np.array([topology(mask) for mask in masks])
        linked=NEXT[2]
        jump=abs(attributes[linked,0]-attributes[:,0])
        candidate_ranges=attributes[:,0]
        interesting=int(np.argmax(jump))
        merit=goal+1.47*float(jump[interesting])+1.05*float(candidate_ranges.max())+.04*np.ptp(attributes[:,1])
        ranked.append((merit,palette,dict(estimated_weakest_changes=changes,rank=float(merit),
                                         widest_closed_window_fraction=float(candidate_ranges.max()),
                                         best_one_turn_window_change=float(jump[interesting]),
                                         rear_before=STATES[interesting].tolist(),rear_after=STATES[linked[interesting]].tolist())))
    ranked.sort(key=lambda x:x[0],reverse=True)
    print('Screened',len(ranked),'leading candidates for a closed opening',flush=True)
    return ranked


def saved(source,metadata,design,out):
    _,definition,notes=design
    n=metadata['n']
    width=n//3
    dimensions=(n,width,n)
    origin=-np.array(dimensions,dtype=np.float32)*.5-1
    axes=[np.arange((length+2)*2+1,dtype=np.float32)*.5+first for length,first in zip(dimensions,origin)]
    x,z=np.meshgrid(axes[0],axes[2],indexing='ij')
    outline=fan(x,z,n,definition)
    rear=lift_field(outline,x,z,axes[1],n,2,.83,.20,2.06)
    fixed=source['points'][~layer_mask(source['points'],n,1,1)]
    cell=[slice(3,-3,2)]*3
    dots=np.column_stack(np.nonzero(rear[tuple(cell)]>.00731))-np.array(dimensions)//2+np.array([0,width,0])
    body=np.vstack((fixed,dots)).astype(np.int16)
    slices=np.concatenate((source['slab_fields'][:2],rear[None]))
    depth,audit=depth_audit(body,n)
    pattern=source['arms'].copy()
    pattern[2]=outline[3:-3:2,3:-3:2].T[::-1]>.0
    cast=np.stack([np.logical_or.reduce([np.rot90(part,-angle) for part,angle in zip(pattern,state)]) for state in STATES])
    initial=notes['rear_before']
    final=notes['rear_after']
    ids=[STATES.tolist().index(initial),STATES.tolist().index(final)]
    path=[(1,1,1)]
    rotated=np.array(initial)*np.pi/2
    detail=dict(metadata,moves=path,checkpoints=[0,1],labels=['window','fan'],subjects=['window','fan'],depth_states=audit,
                rear_fan=notes,phase_angles=rotated.tolist(),fan_parameters=definition.tolist())
    np.savez_compressed(out,points=body,targets=cast[ids],shadows=cast[ids],slab_fields=slices,depth_shadows=depth,arms=pattern)
    out.with_suffix('.json').write_text(json.dumps(detail,indent=2),encoding='utf-8')


def compare(model,framing,out):
    info,scene,slots,_,_=load_model(model,.082,(1360,765),1,.62,'gallery',solid_slabs=True,
                                   tilt=TILT,protect_thin=True,soft_normals=True,framing=framing)
    scene.environment='plaster'
    scene.prepare_satin()
    scene.prepare_canvas()
    body,norm=scene.faces,scene.normal
    notes=info['rear_fan']
    for layer,angle in enumerate(info['phase_angles']):
        active=layer_mask(slots,scene.n,1,layer-1)
        body,norm=transform(body,norm,active,1,angle)
    rear=layer_mask(slots,scene.n,1,1)
    stem=[]
    guide=Image.new('RGB',(1365,417),'#1b262b')
    draw=ImageDraw.Draw(guide)
    draw.text((12,8),'Only the rear fan turns. The front layers, light, camera and wall stay fixed.',fill='#f0e4cb')
    for i,part in enumerate((0.,.50,1.)):
        moved,orient=transform(body,norm,rear,1,np.pi/2*part)
        photo=scene.render(moved,orient)
        image=photo.resize((455,256),Image.Resampling.LANCZOS)
        guide.paste(image,(455*i,26))
        fold,span=topology(scene.shadow)
        main=scene.wall_mask()
        display=Image.fromarray(np.where(main[...,None],np.array([29,40,47]),np.array([240,231,206])).astype(np.uint8))
        guide.paste(display.resize((110,110),Image.Resampling.LANCZOS),(455*i+172,289))
        draw.text((455*i+15,402),f'{int(90*part)}°',fill='#f0e4cb')
        stem.append(dict(turned_degrees=int(part*90),largest_bounded_bright_fraction=fold,shadow_stretch=span,
                         complete_shadow=scene.projection_in_camera()))
    guide.save(out/'rear-reveal.jpg',quality=94)
    (out/'actual-rear-reveal.json').write_text(json.dumps(dict(shape=notes,shot=stem),indent=2),encoding='utf-8')
    print(stem,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('framing',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--options',type=int,default=8192)
    p.add_argument('--seed',type=int,default=942716)
    a=p.parse_args()
    description=json.loads(a.source.with_suffix('.json').read_bytes())
    a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.source) as source:
        arrays={k:source[k] for k in source.files}
    candidates=select(arrays['arms'][:2],49,a.options,a.seed)
    for i,entry in enumerate(candidates[:4],1):
        folder=a.out/f'fan-{i}'
        folder.mkdir(exist_ok=True)
        model=folder/'fan.npz'
        saved(arrays,description,entry,model)
        compare(model,a.framing,folder)
