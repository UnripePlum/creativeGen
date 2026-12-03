"""Find equivalent legal turns that avoid isolated rectangular wall shadows."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from adaptive_motion import TILT, cast, wall_change
from render import load_model, transform
from search import layer_mask, poses, rotate


ACTIONS = tuple(product(range(3),(-1,0,1),(-1,1)))
BACK = {i: i^1 for i in range(len(ACTIONS))}
CONNECT = np.ones((3,3),dtype=bool)


def turn(frame, action):
    axis, layer, sign = ACTIONS[action]
    active = frame[:,0,axis]==layer
    if not active.any():
        return None
    move = frame.copy()
    moving = move[active].copy()
    a, b = (axis+1)%3, (axis+2)%3
    moving[...,a],moving[...,b] = -sign*moving[...,b].copy(), sign*moving[...,a].copy()
    move[active]=moving
    return move


def go(state, route):
    for move in route:
        state = turn(state, move)
        if state is None:
            raise ValueError('An expected Reef movement has no geometry.')
    return state


def walks(state, level, last_path=()):
    if not level:
        yield state.tobytes(), last_path
        return
    for action in range(len(ACTIONS)):
        if last_path and BACK[last_path[-1]]==action:
            continue
        following=turn(state,action)
        if following is not None:
            yield from walks(following,level-1,(*last_path,action))


def equivalent(start,end,minimum,maximum):
    routes=set()
    for length in range(minimum,maximum+1):
        prefix=length//2
        suffix=length-prefix
        backwards=defaultdict(list)
        for key,path in walks(end,suffix):
            backwards[key].append(tuple(BACK[i] for i in reversed(path)))
        for key,path in walks(start,prefix):
            for following in backwards.get(key,()):
                if path and following and path[-1] == BACK[following[0]]:
                    continue
                routes.add((*path,*following))
    return sorted(routes,key=lambda path:(len(path),path))


def silhouette_stats(mask):
    glued=ndimage.binary_closing(mask,iterations=1)|mask
    tagged,count=ndimage.label(glued,CONNECT)
    area=np.bincount(tagged[mask],minlength=count+1)
    if len(area)<=2:
        return 0.,0.
    core=int(np.argmax(area[1:]))+1
    pieces=list(ndimage.find_objects(tagged))
    mass=int(mask.sum())
    rectangular=0.
    for j, extent in enumerate(pieces,1):
        if j==core or area[j]<5:
            continue
        h,w=tuple(side.stop-side.start for side in extent)
        if min(h,w)>=3:
            rectangular=max(rectangular, area[j]/mass*(area[j]/(h*w))**1.5)
    return rectangular, 1-area[core]/mass


def light_grid(points,n,step=3):
    coordinate=points[:,[0,2]]-points[:,1,None]*np.tan(np.deg2rad(TILT))
    side=step*(n+8)
    pix=np.rint(coordinate*step).astype(int)+side//2
    result=np.zeros((side,side),dtype=bool)
    result[side-1-pix[:,1],pix[:,0]]=True
    return ndimage.binary_dilation(result,iterations=2)


def summary(images):
    metrics = np.asarray([silhouette_stats(mask) for mask in images])
    speed=np.asarray([wall_change(a,b) for a,b in zip(images,images[1:])])
    return dict(mean_rectangle=float(metrics[:,0].mean()),max_rectangle=float(metrics[:,0].max()),
                mean_secondary=float(metrics[:,1].mean()),max_secondary=float(metrics[:,1].max()),
                p95_step=float(np.quantile(speed,.95)))


def evaluate(sequence,starting,points,groups,n,substeps,cache,scene=None,normals=None):
    state=starting.copy()
    pictures=[]
    slots=groups.copy()
    form=points.copy()
    orient=normals.copy() if normals is not None else None
    for move in sequence:
        axis,layer,sign=ACTIONS[move]
        active=layer_mask(slots,n,axis,layer)
        sig=(state.tobytes(),move)
        if sig not in cache:
            samples=[]
            fixed=scene.fixed_piece_buffers(form,active) if scene is not None else None
            for value in substeps:
                if scene is not None:
                    raw=cast(scene,form,active,axis,sign,value,fixed)
                    photo=raw[::3,::3].copy()
                else:
                    part=form.copy()
                    part[active]=rotate(part[active],axis,sign*value*np.pi/2)
                    photo=light_grid(part,n)
                samples.append(photo)
            cache[sig]=samples
        pictures.extend(cache[sig])
        state=turn(state,move)
        if scene is None:
            form[active]=np.rint(rotate(form[active],axis,sign*np.pi/2))
        else:
            form,orient=transform(form,orient,active,axis,sign*np.pi/2)
        slots[active]=np.rint(rotate(slots[active],axis,sign*np.pi/2)).astype(slots.dtype)
    return summary(pictures),pictures


def quality(record, length, minimum):
    return (1.7*record['mean_rectangle']+.75*record['max_rectangle']+.65*record['mean_secondary']+
            .24*record['max_secondary']+.22*record['p95_step']+.02*(length-minimum))


def store_panel(entries,path):
    total=len(entries)
    tile=130
    canvas=Image.new('RGB',(12*tile, (tile+25)*total),'#17262d')
    labels=ImageDraw.Draw(canvas)
    for i,(label,frames) in enumerate(entries):
        frames=np.asarray(frames)
        occupied=frames.any(0)
        yy,xx=np.nonzero(occupied)
        bounds=(xx.min()-3,yy.min()-3,xx.max()+4,yy.max()+4)
        for j, frame in enumerate(frames[np.linspace(0,len(frames)-1,12).round().astype(int)]):
            display=Image.fromarray(np.uint8(230-186*frame)).convert('RGB').crop(bounds)
            display.thumbnail((tile-4,tile-4),Image.Resampling.LANCZOS)
            canvas.paste(display,(j*tile+(tile-display.width)//2,i*(tile+25)+22))
        labels.text((13,i*(tile+25)+5),label,fill='#efe4cf')
    canvas.save(path,quality=94)


def run(model,camera,out,max_extra):
    desc,scene,tags,_,_=load_model(model,.055,(360,202),1,.62,'gallery',signed=True,
                                   tilt=TILT,protect_thin=True,framing=camera)
    n=scene.n
    width=n//3
    with np.load(model) as saved:
        asset={key:saved[key] for key in saved.files}
    points=asset['points']
    labels=((points+n//2)//width-1)*width
    slot=np.unique(labels//width,axis=0).astype(np.int8)
    home=np.concatenate((slot[:,None],np.repeat(np.eye(3,dtype=np.int8)[None],len(slot),axis=0)),axis=1)
    given=tuple(ACTIONS.index(tuple(action)) for action in desc['moves'])
    first=desc['checkpoints'][1]
    start,end=home,go(home,given)
    wave=go(home,given[:first])
    out.mkdir(parents=True,exist_ok=True)
    output={}
    panels=[]
    choices=[]
    for section,(a,b,original) in enumerate(((start,wave,given[:first]),(wave,end,given[first:])),1):
        calibrated=equivalent(a,b,len(original),len(original)+max_extra)
        if original not in calibrated:
            raise RuntimeError('The existing run did not lead to the design hold.')
        print('Exact routes',section,len(calibrated),flush=True)
        mesh,direction,groups=scene.faces,scene.normal,tags.copy()
        coarse,support = points.copy(),labels.copy()
        if section==2:
            for action in given[:first]:
                axis,layer,sign=ACTIONS[action]
                selected=layer_mask(groups,n,axis,layer)
                mesh,direction=transform(mesh,direction,selected,axis,sign*np.pi/2)
                groups[selected]=np.rint(rotate(groups[selected],axis,sign*np.pi/2)).astype(groups.dtype)
                moved=layer_mask(support,n,axis,layer)
                coarse[moved]=np.rint(rotate(coarse[moved],axis,sign*np.pi/2)).astype(coarse.dtype)
                support[moved]=np.rint(rotate(support[moved],axis,sign*np.pi/2)).astype(support.dtype)
        coarse_cache={}
        merit={}
        for route in calibrated:
            # The cached rotations always use subvoxel positions.
            record,_=evaluate(route,a,coarse.astype(float),support,n,np.linspace(0,1,7),coarse_cache)
            merit[route]=quality(record,len(route),len(original))
        best=sorted(merit,key=merit.get)[:9]
        best.extend(route for route in (original,) if route not in best)
        physical_cache={}
        compared=[]
        section_panels={}
        for route in best:
            lit,frames=evaluate(route,a,mesh,groups,n,np.linspace(0,1,13),physical_cache,scene,direction)
            score=quality(lit,len(route),len(original))
            compared.append((score,route,lit))
            section_panels[route]=frames
        compared.sort()
        selected=compared[0][1]
        choices.append(selected)
        panels.append((f'Section {section} | original {len(original)} turns',section_panels[original]))
        if selected!=original:
            panels.append((f'Section {section} | alternate {len(selected)} turns',section_panels[selected]))
        summaries=[dict(turns=[ACTIONS[m] for m in route],score=score,original=route==original,**lit)
                   for score,route,lit in compared]
        output[str(section)]=dict(candidates=len(calibrated),selected=summaries[0],compared=summaries)
        print(section,summaries[0],flush=True)
    new=[ACTIONS[m] for route in choices for m in route]
    check=[0,len(choices[0]),len(new)]
    baseline=poses(points,n,desc['moves'])
    changed=poses(points,n,new)
    for old,now in zip(desc['checkpoints'],check):
        np.testing.assert_array_equal(baseline[old],changed[now])
    np.savez_compressed(out/'equivalent.npz',**asset)
    description=dict(desc,moves=new,checkpoints=check)
    (out/'equivalent.json').write_text(json.dumps(description,indent=2),encoding='utf-8')
    (out/'routes.json').write_text(json.dumps(dict(all_held_point_coordinates_identical=True,
                                                routes=output),indent=2),encoding='utf-8')
    store_panel(panels,out/'equivalent-paths.jpg')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('camera',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--extra',type=int,choices=(0,1,2),default=2)
    args=parser.parse_args()
    run(args.model,args.camera,args.out,args.extra)
