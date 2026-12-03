"""Lift generated contours in three perpendicular planes, then turn the resulting relief."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from beam_robustness import ray_pixels
from cinematic_take import keys,place
from guarded_surface import photograph
from reef_routes import ACTIONS,BACK
from search import depth_audit,lattice,layer_mask,move,poses,project
from render import load_model
from shape_diversity import encoded,normalize


TILT=(6.1,3.4)
NEIGHBORS=ndimage.generate_binary_structure(3,1)


def bank(path):
    with np.load(path) as saved:
        return np.asarray(saved['arms'],dtype=np.float32)


def rules(random):
    return (random.uniform(.70,.99,3),random.uniform(-np.pi,np.pi,3),
            random.uniform(-.095,.095,(3,3)),random.uniform(.03,.17,3),
            random.uniform(.033,.061,3),random.uniform(-.40,.40,3))


def geometry(grid,n,patterns,parameters):
    scale,roll,destination,bending,thickness,twist=parameters
    half=n//2
    normalized=grid/(n-1)
    solid=np.zeros(len(grid),dtype=bool)
    for axis in range(3):
        around=normalized-destination[axis]
        a,b=(axis+1)%3,(axis+2)%3
        xx,zz=around[:,a],around[:,b]
        x=np.cos(roll[axis])*xx-np.sin(roll[axis])*zz
        z=np.sin(roll[axis])*xx+np.cos(roll[axis])*zz
        bend=bending[axis]*np.sin((x+z)*5.8+twist[axis])+twist[axis]*x
        dose=np.abs(around[:,axis]-bend)
        candidates=dose<thickness[axis]*1.65
        if not candidates.any():
            continue
        mask=patterns[axis]
        dimension=mask.shape[0]
        coords=(dimension-1)*np.vstack((.5-z[candidates]/scale[axis],.5+x[candidates]/scale[axis]))
        interior=ndimage.distance_transform_edt(mask>=.5)/(dimension-1)
        width=ndimage.map_coordinates(interior,coords,order=1,mode='constant')
        pin=np.flatnonzero(candidates)
        solid[pin]=solid[pin]|((width>.004)&(dose[pin]<thickness[axis]*(.45+9*np.minimum(width,.135))))
    volume=solid.reshape(n,n,n)
    volume=ndimage.binary_closing(volume,structure=NEIGHBORS)|volume
    groups,count=ndimage.label(volume,NEIGHBORS)
    sizes=np.bincount(groups.ravel(),minlength=count+1)
    valid=sizes>=max(8,round(.003*sizes[1:].max(initial=1)))
    valid[0]=False
    return grid[valid[groups.ravel()]], (int(valid.sum()),int(sizes[1:].max(initial=0)))


def frame(points,n):
    p=ray_pixels(points,n,(*TILT,0.))
    image=np.zeros(n*n+1,dtype=bool)
    image[p]=True
    return image[:-1].reshape(n,n)


def character(image):
    repaired=ndimage.binary_closing(image)|image
    groups,count=ndimage.label(repaired)
    size=np.bincount(groups[image],minlength=count+1)[1:]
    aperture=ndimage.binary_fill_holes(image)&~image
    return float(size.max(initial=0)/max(1,image.sum())),float(aperture.sum()/max(1,image.sum()))


def diff(a,b):
    return (a^b).bit_count()/max(1,(a|b).bit_count())


def explore(initial,n,random,steps):
    shape=initial
    captured=frame(shape,n)
    used=[encoded(captured)]
    normalized=[encoded(normalize(captured,36))]
    silhouette=[character(captured)]
    route=[]
    distances=[]
    axes={0:0,1:0,2:0}
    previous=None
    for _ in range(steps):
        options=[]
        for index,(axis,layer,sign) in enumerate(ACTIONS):
            if index==BACK.get(previous) or not layer_mask(shape,n,axis,layer).any():
                continue
            next_=move(shape,n,(axis,layer,sign))
            mask=frame(next_,n)
            code=encoded(mask)
            if code in used:
                continue
            raw=diff(used[-1],code)
            if raw<.13:
                continue
            compact,hole=character(mask)
            std=normalize(mask,36)
            d=min(diff(encoded(std),record) for record in normalized)
            mass=mask.sum()/mask.size
            utility=(.58*raw+.46*d+.19*compact+.11*min(hole*4,1.)
                     -.11*abs(mass-.22)-.018*axes[axis]+random.uniform(0,.21))
            options.append((utility,index,next_,code,encoded(std),raw,compact,hole))
        if not options:
            return None
        _,index,shape,code,pattern,value,compact,hole=max(options,key=lambda a:a[0])
        previous=index
        route.append(ACTIONS[index])
        axes[ACTIONS[index][0]]+=1
        used.append(code)
        normalized.append(pattern)
        silhouette.append((compact,hole))
        distances.append(value)
    profile=np.asarray(silhouette)
    variety=min(diff(normalized[a],normalized[b]) for a,b in ((0,4),(0,8),(4,8)))
    score=.51*np.min(distances)+.6*variety+.29*profile[:,0].mean()+.22*profile[:,1].max()
    return dict(moves=route,score=float(score),least_change=float(np.min(distances)),
                max_aperture=float(profile[:,1].max()),coherence=float(profile[:,0].mean()),
                normalized_held_distance=variety,axes=[axes[i] for i in range(3)])


def store(out,records,art,high,camera):
    index=out/'scenes.json'
    report=[]
    sheet=Image.new('RGB',(1482,len(records)*289),'#14242a')
    text=ImageDraw.Draw(sheet)
    for i,(fit,parameters) in enumerate(records):
        n=69
        points,stats=geometry(high,n,art,parameters)
        visits=poses(points,n,fit['moves'])
        checkpoints=[0,4,8]
        target=np.stack([project(visits[i],n) for i in checkpoints])
        atlas,info=depth_audit(points,n)
        move_log=dict(n=n,moves=fit['moves'],checkpoints=checkpoints,
                      subjects=['form']*3,labels=['form']*3,depth_states=info)
        stem=out/f'whorl-{i+1}'
        np.savez_compressed(stem,points=points,targets=target,shadows=target,depth_shadows=atlas)
        stem.with_suffix('.json').write_text(json.dumps(move_log,indent=2),encoding='utf-8')
        spec,scene,tags,_,goals=load_model(stem.with_suffix('.npz'),.19,(816,459),1,.69,'gallery',
                                           signed=True,tilt=TILT,protect_thin=True,soft_normals=True,framing=camera,
                                           cavity_strength=.41)
        scene.environment='plaster'
        scene.prepare_satin()
        camera_values=keys(json.loads(camera.read_bytes()))
        camera_values[4]*=1.11
        place(scene,camera_values)
        candidates=photograph(scene,scene.faces,scene.normal,tags,spec,goals)
        for j,(photo,_,_) in enumerate(candidates):
            sheet.paste(photo.resize((490,276),Image.Resampling.LANCZOS),(3+493*j,19+289*i))
            if i==0:
                photo.save(out/f'whorl-held-{j}.png')
        text.text((12,i*289+4),f'Whorl {i+1}',fill='#eddfc8')
        summary=dict(source=str(stem.with_suffix('.npz')),body_components=stats[0],body_voxels=len(points),
                     cast_sizes=[int(x[1].sum()) for x in candidates],actual_held_iou=[x[2] for x in candidates],**fit)
        report.append(summary)
        print(summary,flush=True)
    sheet.save(out/'three-perpendicular-forms.jpg',quality=93)
    index.write_text(json.dumps(report,indent=2),encoding='utf-8')


def run(source,camera,out,attempts,seed):
    random=np.random.default_rng(seed)
    art=bank(source)
    n=45
    coarse=lattice(n)
    trials=[]
    for _ in range(attempts):
        layout=rules(random)
        body,parts=geometry(coarse,n,art,layout)
        if not 650<len(body)<6000 or parts[1]/len(body)<.39:
            continue
        screening=[p for p in (explore(body,n,random,8) for _ in range(3))
                   if p and min(p['axes'])>0]
        if screening:
            retained=max(screening,key=lambda opt:opt['score'])
            trials.append((retained,layout))
    if not trials:
        raise RuntimeError('No sculptural shape finished a mixed-axis route.')
    out.mkdir(parents=True,exist_ok=True)
    selected=sorted(trials,key=lambda order:order[0]['score'],reverse=True)[:4]
    (out/'search.json').write_text(json.dumps(dict(seed=seed,design_attempts=attempts,
                                    accepted_layouts=len(trials),source=str(source)),indent=2),encoding='utf-8')
    store(out,selected,art,lattice(69),camera)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--attempts',type=int,default=180)
    p.add_argument('--seed',type=int,default=191184)
    a=p.parse_args()
    run(a.source,a.camera,a.out,a.attempts,a.seed)
