"""Visit 64 different shadows with legal mixed-axis turns and close the sculpture loop."""

import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from beam_robustness import ray_pixels
from cinematic_take import ease, keys, place
from reef_routes import ACTIONS, BACK
from render import FPS, load_model, transform
from search import layer_mask, move, poses, rotate
from shape_diversity import encoded, normalize


TILT = (.65,.55)


def signatures(points,n,axis,sign):
    other = np.rint(rotate(points,axis,sign*np.pi/2)).astype(points.dtype)
    return tuple(wall_key(p,n) for p in (points,other))


def wall_key(points,n):
    ids = ray_pixels(points,n,(*TILT,0.))
    mask = np.zeros(n*n+1,dtype=bool)
    mask[ids]=True
    return encoded(mask[:-1])


def gap(a,b):
    return (a^b).bit_count()/max(1,(a|b).bit_count())


def conjugate(action,axis,sign):
    old,layer,direction = action
    mapped = np.rint(rotate(np.eye(3),axis,sign*np.pi/2)).astype(int)[old]
    new = int(np.flatnonzero(mapped)[0])
    orientation = int(mapped[new])
    return new,layer*orientation,direction*orientation


def endings(first, last, n, axis, sign, reserved):
    ranked=[]
    for order in permutations((-1,0,1)):
        path=[(axis,layer,sign) for layer in order]
        track=poses(first,n,path)
        np.testing.assert_array_equal(track[-1],last)
        shadow=[wall_key(p,n) for p in track]
        if len(set(shadow))==4 and not set(shadow[1:-1])&reserved:
            pace=min(gap(a,b) for a,b in zip(shadow,shadow[1:]))
            ranked.append((pace,path,set(shadow[1:-1])))
    return sorted(ranked, key=lambda item:item[0],reverse=True)


def join(prefix,axis,sign,whole,inverse):
    junction = [conjugate((which,layer,-direction),axis,sign) for which,layer,direction in reversed(prefix)]
    return [*prefix,*whole,*junction,*inverse]


def explore(points,n,story,attempts,seed):
    rng=np.random.default_rng(seed)
    beginning=poses(points,n,story)
    accepted=[]
    for attempt in range(attempts):
        axis=int(rng.choice([0,2]))
        sign=int(rng.choice([-1,1]))
        sequence=[signatures(figure,n,axis,sign) for figure in beginning]
        visited=set().union(*sequence)
        if len(visited)!=2*len(beginning):
            continue
        path=list(story)
        live=beginning[-1]
        last=ACTIONS.index(tuple(story[-1])) if story else None
        frequencies=Counter(x[0] for x in story)
        while len(path)<29:
            possible=[]
            for index,action in enumerate(ACTIONS):
                if index==BACK.get(last) or not layer_mask(live,n,*action[:2]).any():
                    continue
                proposed=move(live,n,action)
                shape=signatures(proposed,n,axis,sign)
                if shape[0]==shape[1] or any(item in visited for item in shape):
                    continue
                before=sequence[-1]
                values=[gap(first,second) for first,second in zip(shape,before)]
                recent=[gap(a,b) for previous in sequence[-7:] for a,b in zip(shape,previous)]
                weight=min(values)+.18*np.mean(values)+.24*min(recent)-.015*frequencies[action[0]]
                weight+=rng.uniform(0,.24)
                possible.append((weight,index,proposed,shape))
            if not possible:
                break
            _,last,live,shape=max(possible,key=lambda row:row[0])
            path.append(ACTIONS[last])
            frequencies[path[-1][0]]+=1
            sequence.append(shape)
            visited.update(shape)
        if len(path)!=29:
            continue
        home=np.rint(rotate(points,axis,sign*np.pi/2)).astype(points.dtype)
        rotated_live=np.rint(rotate(live,axis,sign*np.pi/2)).astype(live.dtype)
        front=endings(live,rotated_live,n,axis,sign,visited)
        back=endings(home,points,n,axis,-sign,visited)
        bridges=[(min(a,b),head,tail) for a,head,middle in front for b,tail,outside in back if not middle&outside]
        if not bridges:
            continue
        _,entry,exit_=max(bridges,key=lambda item:item[0])
        legal=join(path,axis,sign,entry,exit_)
        states=poses(points,n,legal)
        np.testing.assert_array_equal(states[-1],points)
        walls=[wall_key(p,n) for p in states]
        if len(set(walls[:-1]))!=64:
            continue
        transitions=np.array([gap(a,b) for a,b in zip(walls,walls[1:])])
        medium=np.quantile(transitions,.2)
        score=float(.7*transitions.min()+.5*medium+.25*transitions.mean())
        accepted.append(dict(score=score, min_grid_change=float(transitions.min()),
                             mean_grid_change=float(transitions.mean()),turns=legal,
                             global_axis=axis,global_sign=sign,grid_change=transitions.tolist()))
    if not accepted:
        raise RuntimeError('No sampled closed loop has 64 distinct silhouettes.')
    return sorted(accepted,key=lambda row:row['score'],reverse=True)


def snapshots(scene,slots,route):
    form,normal=scene.faces,scene.normal
    for axis,layer,sign in route:
        yield form,normal,slots.copy()
        active=layer_mask(slots,scene.n,axis,layer)
        form,normal=transform(form,normal,active,axis,sign*np.pi/2)
        slots[active]=np.rint(rotate(slots[active],axis,sign*np.pi/2)).astype(slots.dtype)
    yield form,normal,slots


def make_panel(path, all_masks):
    count=len(all_masks)
    side=122
    board=Image.new('RGB',(8*side,((count+7)//8)*(side+22)),'#15242b')
    text=ImageDraw.Draw(board)
    for index,mask in enumerate(all_masks):
        content=Image.fromarray(np.uint8(226-186*normalize(mask,110))).convert('RGB')
        x,y=(index%8)*side,(index//8)*(side+22)
        board.paste(content,(x+6,y+21))
        text.text((x+8,y+5),f'{index+1:02d}',fill='#e5d3b3')
    board.save(path,quality=94)


def actual(model,camera,out,route):
    _,scene,slots,_,_=load_model(model,.055,(800,450),1,.62,'gallery',signed=True,tilt=TILT,
                                 protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.48)
    scene.environment='patina'
    scene.prepare_satin()
    framing=keys(json.loads(camera.read_bytes()))
    framing[4]*=1.13
    place(scene,framing)
    rows, masks = [], []
    weakest=[]
    for j,(form,norm,_) in enumerate(snapshots(scene,slots.copy(),route)):
        capture=scene.render(form,norm)
        shape=scene.shadow.copy()
        mask=encoded(shape)
        minimum=np.min(scene.view_coordinates(form.reshape(-1,3))[:,:2],axis=0)
        maximum=np.max(scene.view_coordinates(form.reshape(-1,3))[:,:2],axis=0)
        rows.append(dict(state=j,wall_completeness=scene.projection_in_camera(),
                         wall_occlusion=scene.occluded_wall_fraction,
                         object_inside_frame=bool((minimum>=0).all() and (maximum<np.array(scene.size)).all())))
        if masks:
            weakest.append(gap(encoded(masks[-1]),mask))
        masks.append(shape)
        if j in (0,3,7,15,23,31,37,45,53,61,64):
            capture.save(out/f'held-{j:02d}.jpg',quality=94)
    if not np.array_equal(masks[0],masks[-1]):
        raise ValueError('The first and last actual wall masks do not match.')
    make_panel(out/'64-mixed-shadows.jpg',masks[:-1])
    distinct = len({encoded(mask) for mask in masks[:-1]})
    shape_classes=set()
    for view in masks[:-1]:
        normalized = normalize(view,60)
        shape_classes.add(min(encoded(np.rot90(normalized,k)) for k in range(4)))
    return dict(actual_unique_shadows=distinct,normalized_rotation_classes=len(shape_classes),
                minimum_actual_shadow_change=min(weakest),mean_actual_shadow_change=float(np.mean(weakest)),
                per_turn_shadow_change=weakest,observed_states=rows,
                min_coverage=min(k['wall_completeness'] for k in rows),
                max_narrative_overlap=max(rows[k]['wall_occlusion'] for k in (0,3,7)))


def sequence_film(model,camera,out,route,story):
    _,scene,slots,_,_=load_model(model,.055,(960,540),1,.62,'gallery',signed=True,tilt=TILT,
                                 protect_thin=True,soft_normals=True,framing=camera,cavity_strength=.48)
    framing=keys(json.loads(camera.read_bytes()))
    framing[4]*=1.13
    scene.environment='patina'
    scene.prepare_satin()
    place(scene,framing)
    file=out/'REEF_64_TURNS.mp4'
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r',str(FPS),
         '-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',str(file)]
    pipe=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    used=0
    pauses=(0,3,7,64) if story else (0,16,32,48,64)
    try:
        for j,(form,norm,groups) in enumerate(snapshots(scene,slots.copy(),route)):
            still=scene.render(form,norm).tobytes()
            wait=26 if j in pauses else 2
            for _ in range(wait):
                pipe.stdin.write(still)
            used+=wait
            if j==len(route):
                break
            axis,layer,sign=route[j]
            active=layer_mask(groups,scene.n,axis,layer)
            fixed=scene.fixed_piece_buffers(form,active)
            travel=10 if story and j<7 else 7
            for i in range(travel):
                around=sign*ease((i+1)/(travel+1))*np.pi/2
                turned,normal=transform(form,norm,active,axis,around)
                pipe.stdin.write(scene.render(turned,normal,fixed=fixed).tobytes())
            used+=travel
            if j%16==15:
                print('Rendered legal turns',j+1,flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError('The mixed-turn film could not be encoded.')
    finally:
        if pipe.poll() is None:
            pipe.stdin.close()
            pipe.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(file),'-f','null','-'],check=True)
    return used


def run(model,camera,out,attempts,seed,film,free):
    data=json.loads(model.with_suffix('.json').read_bytes())
    with np.load(model) as origin:
        points=origin['points']
    out.mkdir(parents=True,exist_ok=True)
    story=[] if free else data['moves']
    candidates=explore(points,data['n'],story,attempts,seed)
    winner=candidates[0]
    note=dict(seed=seed,attempts=attempts,accepted_routes=len(candidates),selected=winner,
              original_story_prefix=len(story))
    print(attempts,len(candidates),winner['min_grid_change'],winner['mean_grid_change'],flush=True)
    note.update(actual(model,camera,out,winner['turns']))
    if note['actual_unique_shadows']!=64:
        raise RuntimeError('The selected path lost diversity after optical rendering.')
    (out/'64-turns.json').write_text(json.dumps(note,indent=2),encoding='utf-8')
    if film:
        note['film_frames']=sequence_film(model,camera,out,winner['turns'],story)
        (out/'64-turns.json').write_text(json.dumps(note,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--attempts',type=int,default=136)
    p.add_argument('--seed',type=int,default=446823)
    p.add_argument('--film',action='store_true')
    p.add_argument('--free',action='store_true',help='Optimize all turns without the seven-move story prefix')
    a=p.parse_args()
    run(a.model,a.camera,a.out,a.attempts,a.seed,a.film,a.free)
