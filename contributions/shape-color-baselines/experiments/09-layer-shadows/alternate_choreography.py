"""Find alternative rigid turns whose held sculpture geometry is exactly the same."""

import argparse
from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage

from render import FPS,load_model,transform
from search import layer_mask,move,pixel_ids,poses,project,rotate
from shorten import ACTIONS, invert


def walk(geometry,depth):
    directory=defaultdict(list)
    frontier=[(geometry,())]
    for _ in range(depth+1):
        following=[]
        for current,route in frontier:
            stamp=current.tobytes()
            if len(directory[stamp])>=4:
                continue
            directory[stamp].append(route)
            if len(route)>=depth:
                continue
            for action in ACTIONS:
                if route and invert(route[-1:])==(action,):
                    continue
                proposal=move(current,9,action)
                if not np.array_equal(proposal,current):
                    following.append((proposal,(*route,action)))
        frontier=following
    return directory


def exchange(signature,section):
    count=len(section)
    start,end=signature,poses(signature,9,section)[-1]
    left,right=walk(start,min(3,(count+3)//2)),walk(end,min(3,(count+2)//2))
    candidates={section}
    for meet in left.keys()&right.keys():
        for a,b in product(left[meet],right[meet]):
            joined=a+invert(b)
            repeated=any(a[:2]==b[:2]==c[:2] for a,b,c in zip(joined,joined[1:],joined[2:]))
            if joined and not repeated and len(joined)<=count+2 and all(x!=invert((y,))[0] for x,y in zip(joined,joined[1:])):
                candidates.add(joined)
    return sorted(candidates,key=lambda route:(len(route),route))


def gap(a,b):
    return (a^b).sum()/max(1,(a|b).sum())


def properties(masks):
    range_=ndimage.binary_dilation(masks[0]|masks[-1],iterations=2)
    outliers,split=[],[]
    for mask in masks[1:-1]:
        soft=mask|ndimage.binary_closing(mask)
        groups,count=ndimage.label(soft,np.ones((3,3),dtype=bool))
        sizes=np.bincount(groups.ravel())[1:]
        split.append(float(1-sizes.max()/soft.sum()) if count else 1.)
        outliers.append(np.count_nonzero(~range_&soft)/max(1,soft.sum()))
    variation=np.array([gap(first,second) for first,second in zip(masks,masks[1:])])
    return dict(mean_spill=float(np.mean(outliers)),mean_fragment_fraction=float(np.mean(split)),
                peak_step_change=float(variation.max()),std_step_change=float(variation.std()))


def costs(measured,move_count):
    return (.43*measured['mean_spill']+.32*measured['mean_fragment_fraction']+
            .13*measured['std_step_change']+.12*measured['peak_step_change']+.008*move_count)


def sample_grid(body,n,route):
    all_masks=[project(body,n)]
    for axis,layer,sign in route:
        active=layer_mask(body,n,axis,layer)
        for part in (.24,.49,.74):
            moment=np.rint(rotate(body[active],axis,sign*np.pi/2*part)).astype(np.int16)
            moment=moment[(abs(moment)<=n//2).all(1)]
            whole=np.concatenate((body[~active],moment))
            all_masks.append(project(whole,n))
        body=move(body,n,(axis,layer,sign))
        all_masks.append(project(body,n))
    return np.stack(all_masks)


def sample_mesh(scene,start,normal,tags,route,actual):
    masks=[]
    snapshots=[]
    coordinates=tags.copy()
    for i in range(len(route)+1):
        held=scene.render(start,normal)
        masks.append(scene.wall_mask())
        snapshots.append(held)
        if i==len(route):
            break
        axis,layer,sign=route[i]
        moving=layer_mask(coordinates,scene.n,axis,layer)
        fixed=scene.fixed_piece_buffers(start,moving)
        for part in (.24,.49,.74):
            midpoint,direction=transform(start,normal,moving,axis,sign*part*np.pi/2)
            image=scene.render(midpoint,direction,fixed=fixed)
            masks.append(scene.wall_mask())
            if part==.49:
                snapshots.append(image)
        start,normal=transform(start,normal,moving,axis,sign*np.pi/2)
        coordinates[moving]=np.rint(rotate(coordinates[moving],axis,sign*np.pi/2)).astype(coordinates.dtype)
    # Casting from the same primitive geometry should recover both original poses.
    for measured,reference in zip((masks[0],masks[-1]),actual):
        np.testing.assert_array_equal(measured,reference)
    return masks,snapshots


def choose(model,out,framing):
    info,scene,tags,_,_=load_model(model,.095,(736,414),1,.78,'gallery',signed=True,penumbra=.29,
                                  tilt=(.65,.55),protect_thin=True,soft_normals=True,framing=framing)
    scene.prepare_satin()
    scene.environment='indigo'
    scene.prepare_canvas()
    n=scene.n
    with np.load(model) as archive:
        sample=archive['points'].copy()
        payload={k:archive[k] for k in archive.files}
    sequence=tuple(tuple(action) for action in info['moves'])
    anchors=info['checkpoints']
    points=poses(sample,n,sequence)
    home=(np.unique(tags,axis=0)/(n//3)*3).astype(np.int16)
    stamp=(home[:,None,:]+[[0,0,0],[1,0,0],[0,1,0]]).reshape(-1,3)
    earlier=poses(stamp,9,sequence)
    body,normal,grid=scene.faces,scene.normal,tags.copy()
    out.mkdir(parents=True,exist_ok=True)
    plans=[]
    edits=[]
    for a,b in zip(anchors,anchors[1:]):
        program=sequence[a:b]
        candidates=exchange(earlier[a],program)
        lower=[]
        for proposed in candidates:
            masks=sample_grid(points[a],n,proposed)
            measure=properties(masks)
            lower.append((costs(measure,len(proposed)),proposed))
        finalists=sorted(lower)[:8]
        allowed=[program,*[route for _,route in finalists if route!=program]]
        actual=[]
        notes=[]
        for label in allowed:
            # End masks are captured once from the published sequence.
            if not actual:
                after,orientation,lookup=body,normal,grid.copy()
                for axis,layer,sign in program:
                    moving=layer_mask(lookup,n,axis,layer)
                    angle=sign*np.pi/2
                    after,orientation=transform(after,orientation,moving,axis,angle)
                    lookup[moving]=np.rint(rotate(lookup[moving],axis,angle)).astype(lookup.dtype)
                scene.render(body,normal); first=scene.wall_mask()
                scene.render(after,orientation); last=scene.wall_mask()
                actual=[first,last]
            physical,frames=sample_mesh(scene,body,normal,grid,label,actual)
            measured=properties(physical)
            notes.append((costs(measured,len(label)),label,measured,frames))
        preferred=min(notes,key=lambda arm:arm[0])
        edits.extend(preferred[1])
        plan=dict(from_turn=a,to_turn=b,total_exact_routes=len(candidates),original=notes[0][2],
                  alternatives=[dict(score=value,route=route,physics=report) for value,route,report,_ in notes],
                  chosen=preferred[1],chose_different=preferred[1]!=program)
        plans.append(plan)
        width=max(len(notes[0][-1]),len(preferred[-1]))
        board=Image.new('RGB',(198*width+6,247),'#131e2a')
        writer=ImageDraw.Draw(board)
        for row,record in enumerate((notes[0],preferred)):
            for col,still in enumerate(record[-1]):
                board.paste(still.resize((194,109),Image.Resampling.LANCZOS),(4+198*col,18+120*row))
            writer.text((4,2+120*row),f'{("Original","Selected")[row]} / {len(record[1])} turns',fill='#f1d2aa')
        board.save(out/f'turns-{a}-{b}.jpg',quality=92)
        body,normal,grid=after,orientation,lookup
        print(json.dumps({k:v for k,v in plan.items() if k!='alternatives'}),flush=True)
    cuts=[0]
    for plan in plans:
        cuts.append(cuts[-1]+len(plan['chosen']))
    np.testing.assert_array_equal(poses(sample,n,sequence)[-1],poses(sample,n,edits)[-1])
    result=dict(info,moves=edits,checkpoints=cuts,original_moves=sequence,original_checkpoints=anchors)
    (out/'route.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    np.savez_compressed(out/'route.npz',**payload)
    (out/'route-comparison.json').write_text(json.dumps(plans,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('framing',type=Path)
    a=parser.parse_args()
    choose(a.model,a.out,a.framing)
