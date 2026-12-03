"""Make a three-layer sculpture optimized for all 64 shadow combinations."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from garden import stencil
from render import e04,load_model,transform
from search import depth_audit, layer_mask, poses, project, rotate


STATES=np.array(list(product(range(4),repeat=3)))
CAMERA=dict(azimuth=-37.,elevation=2.7,center_x_widths=.48,center_z_widths=.027,
            view_height_widths=1.43,lens_distance_widths=5.4,wall_widths=1.63)
TILT=(8.2,3.1)
FOUR=np.array([16,4,1])
NEXT=np.stack([((STATES+step)%4)@FOUR for step in np.eye(3,dtype=int)])
BITS=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(axis=1)


def axial_profile(path):
    source=stencil(path,69,.89,.85)
    if source is None:
        return None
    z,x=np.indices(source.shape)-34
    bearings=np.arctan2(z,x)
    radii=np.hypot(x,z)/34
    bins=np.linspace(-np.pi,np.pi,29)
    ring=np.array([np.quantile(radii[where],.72) if where.any() else 0.
                   for low,high in zip(bins,bins[1:])
                   for where in (source&(bearings>=low)&(bearings<high),)])
    if not ring.any():
        return None
    ring=ndimage.gaussian_filter1d(ring,1.32,mode='wrap')
    return (1.+.43*(ring-ring.mean())/max(.15,ring.max()-ring.min())).clip(.77,1.24)


def arm_path(spec,radial_profile,role,samples=51):
    start,direction,twist,length,stroke,edge=spec
    t=np.linspace(0,1,samples)
    angle=start+direction*twist*(.55*t+.45*t*t)
    r=length*t**.84
    width=stroke*(.60+.40*np.sin(np.pi*t)**.65)*(.20+.80*np.sqrt(1-t))
    accent=np.interp(np.mod(angle+np.pi,2*np.pi),np.linspace(0,2*np.pi,len(radial_profile)+1),
                     np.r_[radial_profile,radial_profile[0]])
    width*=accent*(1.+edge*np.sin(2*np.pi*t+role)*t*t)
    return r*np.cos(angle),r*np.sin(angle),width


def draw_arm(x,z,spec,radial_profile,role):
    center_x,center_z,width=arm_path(spec,radial_profile,role)
    distance=(x[None]-center_x[:,None,None])**2+(z[None]-center_z[:,None,None])**2
    return (distance<=width[:,None,None]**2).any(axis=0)


def portrait(n,params,profile,role):
    z,x=(np.indices((n,n),dtype=np.float32)-n//2)/n
    radius=np.hypot(x,z)
    output=(radius<=params['hub'])
    for spec in params['arms']:
        output |= draw_arm(x,z,spec,profile,role)
    return output&(radius>=params['bore'])


def recipe(rng,role):
    start=rng.uniform(-np.pi,np.pi)
    handed=float(rng.choice([-1.,1.]))
    long=[start,handed,rng.uniform(.78,2.05),rng.uniform(.37,.448),rng.uniform(.058,.081),rng.uniform(.03,.21)]
    if role==1:
        short=[start+rng.uniform(.98,1.72)*handed,handed,rng.uniform(.52,1.33),rng.uniform(.28,.40),
               rng.uniform(.049,.068),rng.uniform(.06,.20)]
        tail=[start+rng.uniform(2.75,3.45)*handed,-handed,rng.uniform(.19,.65),rng.uniform(.19,.283),
              rng.uniform(.051,.065),.13]
        arms=[long,short,tail]
    else:
        short=[start+rng.uniform(2.26,3.50)*handed,-handed if role==0 else handed,rng.uniform(.71,1.97),
               rng.uniform(.27,.395),rng.uniform(.050,.077),rng.uniform(.05,.20)]
        arms=[long,short]
    return dict(arms=arms,hub=rng.uniform(.079,.096),bore=.022)


def catalogue(n,raw,count,seed,use_sdxl):
    names=('coral','frond','shell')
    rng=np.random.default_rng(seed)
    slope=np.tan(np.deg2rad(TILT))
    options=[]
    for role,subject in enumerate(names):
        materials=[(path.stem,profile) for path in sorted(raw.glob(subject+'-*.png'))
                   for profile in (axial_profile(path),) if profile is not None] if use_sdxl else []
        if not materials:
            materials=[('analytic',np.ones(28))]
        bank=[]
        for selected in rng.integers(len(materials),size=count):
            label,profile=materials[int(selected)]
            spec=recipe(rng,role)
            mask=portrait(n,spec,profile,role)
            depth=(role-1)*n/3
            stack=np.stack([ndimage.shift(np.rot90(mask,angle),(-depth*slope[1],-depth*slope[0]),order=0)
                            for angle in range(4)])
            bank.append((label,profile,spec,np.packbits(stack.reshape(4,-1),axis=1)))
        options.append(bank)
    return options


def layout_counts(batch,n,packed):
    layers=[part[:,STATES[:,role]] for role,part in enumerate(packed)]
    wall=np.bitwise_or.reduce(layers)
    area=BITS[wall].sum(axis=-1)
    separate=np.zeros((batch,3,64),dtype=np.float32)
    original=np.zeros_like(separate)
    for role,part in enumerate(layers):
        compare=wall[:,NEXT[role]]
        separate[:,role]=BITS[wall^compare].sum(axis=-1)/BITS[wall|compare].sum(axis=-1)
        others=layers[(role+1)%3]|layers[(role+2)%3]
        original[:,role]=BITS[part&~others].sum(axis=-1)/area
    shared=1-original.sum(axis=1)
    return separate,original,shared,area/(n*n)


def search(options, n, rounds, seed):
    rng=np.random.default_rng(seed)
    bank=[np.stack([item[3] for item in group]) for group in options]
    best=[]
    for seen in range(0,rounds,32):
        count=min(32,rounds-seen)
        draw=np.stack([rng.integers(len(p),size=count) for p in bank],axis=1)
        if best and seen%64==0:
            from_previous=np.array([best[i%len(best)][1] for i in range(count//2)])
            replacement=rng.integers(3,size=count//2)
            from_previous[np.arange(count//2),replacement]=draw[np.arange(count//2),replacement]
            draw[:count//2]=from_previous
        separation,private,overlap,area=layout_counts(count,n,[group[draw[:,i]] for i,group in enumerate(bank)])
        worst=separation.min(axis=(1,2))
        good=np.quantile(separation,.10,axis=(1,2))
        strength=(2.44*worst+1.2*good+1.55*private.min(axis=(1,2))+.27*private.mean(axis=(1,2))
                  -.50*abs(overlap.mean(axis=1)-.215)-1.6*abs(area.mean(axis=1)-.19)
                  -.95*np.maximum(0,area.max(axis=1)-.235))
        for k in np.argsort(strength)[-5:]:
            card=tuple(draw[k].tolist())
            stats=dict(score=float(strength[k]),weakest=float(worst[k]),layer_min=separation[k].min(axis=1).tolist(),
                       layer_unshared_min=private[k].min(axis=1).tolist(),
                       overlap_mean=float(overlap[k].mean()),area_range=[float(area[k].min()),float(area[k].max())])
            best.append((float(strength[k]),card,stats))
        ordered={record[1]:record for record in sorted(best,key=lambda record:record[0])}
        best=sorted(ordered.values(),key=lambda record:record[0],reverse=True)[:37]
    return [(ids,metrics) for _,ids,metrics in best]


def body_volume(forms,n):
    cells=[]
    width=n//3
    start=-(width//2)
    local=np.arange(start,start+width)
    for depth,plane in enumerate(forms):
        row,col=np.nonzero(plane)
        x,z=col-n//2,n//2-row
        distance=ndimage.distance_transform_edt(plane)[row,col]
        angle=np.arctan2(x,z)+depth*.78
        relief=width*.23*np.sin(2*angle)*(np.hypot(x,z)/(.45*n))**.64
        slender=2.3+np.minimum(width*.25,1.12*distance)
        within=abs(local[None]-relief[:,None])<=slender[:,None]
        y=local[None]+(depth-1)*width
        layer=np.column_stack((np.broadcast_to(x[:,None],within.shape)[within],
                               np.broadcast_to(y,within.shape)[within],
                               np.broadcast_to(z[:,None],within.shape)[within]))
        cells.append(layer)
    return np.vstack(cells).astype(np.int16)


def save(out, n, bank, winners, count):
    out.mkdir(parents=True,exist_ok=True)
    (out/'camera.json').write_text(json.dumps(CAMERA,indent=2),encoding='utf-8')
    reports=[]
    sequence=[(1,level,1) for level in (-1,0,1,-1,1,0,1,-1,0,1,0,-1)]
    checkpoints=[0,2,4,7,9,12]
    for number,(indices,scores) in enumerate(winners[:count],1):
        picks=[bank[role][index] for role,index in enumerate(indices)]
        patterns=np.stack([portrait(n,params,profile,role) for role,(_,profile,params,_) in enumerate(picks)])
        geometry=body_volume(patterns,n)
        # Reject a sampled shape that fell apart before evaluating it on a wall.
        for level in (-1,0,1):
            inside=geometry[layer_mask(geometry,n,1,level)]
            grid=np.zeros((n,)*3,dtype=bool)
            grid[tuple((inside+n//2).T)]=True
            _,components=ndimage.label(grid)
            if components!=1:
                break
        else:
            states=poses(geometry,n,sequence)
            np.testing.assert_array_equal(states[0],states[-1])
            shadow=np.stack([project(states[i],n) for i in checkpoints])
            depth,audit=depth_audit(geometry,n)
            info=dict(n=n,moves=sequence,checkpoints=checkpoints,subjects=['depth', 'middle', 'wall'],
                      labels=['current']*len(checkpoints),depth_states=audit,fit_tilt=TILT,
                      input_sources=[item[0] for item in picks],phase='coaxial',screen=scores)
            stamp=out/f'current-{number}'
            stamp.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
            np.savez_compressed(stamp.with_suffix('.npz'),points=geometry,targets=shadow,shadows=shadow,
                                depth_shadows=depth,arms=patterns)
            reports.append(dict(name=stamp.name,selected=[{**item[2],'source':item[0]} for item in picks],stats=scores))
    (out/'sweep.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    if not reports:
        raise ValueError('All ranked options failed the three-part connected volume check')
    print('Ranked',len(winners),'layouts, materialized',len(reports),'with three connected layers',flush=True)


def exact(model,framing,out,smooth=.62,environment='patina'):
    metadata,scene,tags,_,_=load_model(model,.082,(640,360),1,smooth,'gallery',solid_slabs=True,
                                      tilt=TILT,protect_thin=True,soft_normals=True,framing=framing)
    scene.environment=environment
    scene.prepare_satin()
    scene.prepare_canvas()
    walls=[]
    pixels=[]
    stills=[]
    per_layer = []
    object_framing = []
    for layer in range(3):
        choose=layer_mask(tags,scene.n,1,layer-1)
        per_phase=[]
        faces=scene.faces[choose]
        ids=np.arange(4*len(faces),dtype=np.int32).reshape(-1,4)
        triangles=ids[:,[0,1,2,0,2,3]].reshape(-1,3)
        for phase in range(4):
            rotated=rotate(faces.reshape(-1,3),1,phase*np.pi/2)
            coordinates=scene.light_coordinates(rotated)
            rays,_=e04.rasterize(coordinates,triangles,scene.light_size,scene.light_size)
            per_phase.append(rays<scene.wall)
            screen=scene.view_coordinates(rotated)[:,:2]
            object_framing.append(np.minimum(screen.min(0),[scene.width,scene.height]-screen.max(0)))
        per_layer.append(np.stack(per_phase))
    packed=[np.packbits(m.reshape(4,-1),axis=1)[None] for m in per_layer]
    affinity,private,overlap,area=layout_counts(1,scene.light_size,packed)
    n=scene.n
    origin=scene.light_origin
    q=np.rint((abs(origin[0])+np.arange(n)-n//2)*scene.light_step).astype(int)
    for turns in STATES:
        combination=np.logical_or.reduce([m[turn] for m,turn in zip(per_layer,turns)])
        walls.append(combination)
        pixels.append(combination[np.ix_(q,q)])
    rows=np.array(pixels)
    distance=(rows[:,None]^rows[None,:]).sum(axis=(2,3)) / (rows[:,None]|rows[None,:]).sum(axis=(2,3))
    diverse=[0]
    for _ in range(7):
        far=distance[diverse].min(axis=0)
        diverse.append(int(np.argmax(far)))
    out.mkdir(parents=True,exist_ok=True)
    for mask in walls:
        scene.shadow=mask
        coverage=scene.projection_in_camera()
        if coverage<1.:
            raise ValueError(f'At least one of 64 real shadows was cropped: {coverage:.5f} coverage')
    margin=np.min(object_framing,axis=0)
    if (margin<1).any():
        raise ValueError(f'Every sculpture state should fit in the camera, found minimum {margin} pixels')
    sheet=Image.new('RGB',(1060,1268),'#142029')
    draw=ImageDraw.Draw(sheet)
    title=metadata.get('project','Currents')
    draw.text((15,8),f'{title} · Eight combinations under one fixed light',fill='#f2e6ca')
    max_block=0.
    min_cover=1.
    for i,selected in enumerate(diverse):
        mesh=scene.faces.copy()
        normal=scene.normal.copy()
        for layer,phase in enumerate(STATES[selected]):
            use=layer_mask(tags,n,1,layer-1)
            mesh,normal=transform(mesh,normal,use,1,int(phase)*np.pi/2)
        still=scene.render(mesh,normal)
        # Independent union of 12 per-layer casts must reproduce the assembled image.
        np.testing.assert_array_equal(scene.shadow,walls[selected])
        max_block=max(max_block,scene.occluded_wall_fraction)
        min_cover=min(min_cover,scene.projection_in_camera())
        y,x=divmod(i,2)
        seat=(530*x,26+309*y)
        still.thumbnail((530,298))
        sheet.paste(still,seat)
        draw.text((530*x+8,26+309*y+284),'  /  '.join(str(int(d)*90)+'°' for d in STATES[selected]),fill='#f2e6ca')
        stills.append(f'{i+1}: {STATES[selected].tolist()}')
    sheet.save(out/'wall-combinations.jpg',quality=92)
    gallery=Image.new('RGB',(800,800),'#e7dab6')
    for i,wall in enumerate(rows):
        glyph=Image.fromarray(np.where(wall[...,None],np.array([27,35,43]),np.array([236,223,187])).astype(np.uint8))
        y,x=divmod(i,8)
        gallery.paste(glyph.resize((100,100),Image.Resampling.LANCZOS),(100*x,100*y))
    gallery.save(out/'64-wall-masks.jpg',quality=93)
    report=dict(distinct_actual_raster_masks=len({mask.tobytes() for mask in walls}),verified_assembled_casts=len(diverse),
                rear_min_visible_change=float(affinity[0,2].min()),layer_min_visible_change=affinity[0].min(axis=1).tolist(),
                mean_overlap=float(overlap.mean()),layer_min_unshared_fraction=private[0].min(axis=1).tolist(),
                wall_coverage_for_64=1.,min_object_screen_margin=margin.tolist(),
                min_wall_coverage_for_eight=min_cover,max_sculpture_occlusion_for_eight=max_block,
                sampled_states=stills,wall_resolution=[scene.light_size]*2,light_tilt=TILT,
                material=environment,surface_smooth=smooth)
    (out/'actual-wall.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='operation',required=True)
    design=sub.add_parser('design')
    design.add_argument('raw',type=Path)
    design.add_argument('out',type=Path)
    design.add_argument('--analytic',action='store_true')
    design.add_argument('--steps',type=int,default=8704)
    design.add_argument('--seed',type=int,default=8185108)
    design.add_argument('--options',type=int,default=152)
    design.add_argument('--kept',type=int,default=7)
    cast=sub.add_parser('cast')
    cast.add_argument('model',type=Path)
    cast.add_argument('framing',type=Path)
    cast.add_argument('out',type=Path)
    cast.add_argument('--smooth',type=float,default=.62)
    cast.add_argument('--environment',choices=('patina','plaster','bronze'),default='patina')
    a=p.parse_args()
    if a.operation=='design':
        pool=catalogue(45,a.raw,a.options,a.seed,not a.analytic)
        ranked=search(pool,45,a.steps,a.seed+12)
        save(a.out,87,pool,ranked,a.kept)
    else:
        exact(a.model,a.framing,a.out,a.smooth,a.environment)
