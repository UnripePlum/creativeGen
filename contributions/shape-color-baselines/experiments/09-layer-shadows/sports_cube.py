"""Fit a soccer ball, a baseball bat and a basketball in the carved cube."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from reef_cut_cube import aperture_choices, run as carve
from search import lattice, move, pixel_ids


SUBJECTS = ['soccer-ball','baseball-bat','basketball']
SIZE = 320
RADIUS = 128
CENTER = (SIZE-1)/2


def panel(cx, cy, radius, angle):
    phase = angle+np.arange(5)*2*np.pi/5
    return list(zip(cx+radius*np.cos(phase),cy+radius*np.sin(phase)))


def soccer_ball(round_rim=False):
    image = Image.new('L',(SIZE,SIZE))
    draw = ImageDraw.Draw(image)
    draw.ellipse((CENTER-RADIUS,CENTER-RADIUS,CENTER+RADIUS,CENTER+RADIUS),fill=255)
    central = panel(CENTER,CENTER,(.41 if round_rim else .37)*RADIUS,-np.pi/2)
    draw.polygon(central,fill=0)
    for index,(inner_x,inner_y) in enumerate(central):
        theta = -np.pi/2+index*2*np.pi/5
        position,radius=(.65,.15) if round_rim else (.96,.245)
        outer = tuple(CENTER+position*RADIUS*np.array([np.cos(theta),np.sin(theta)]))
        draw.line(((inner_x,inner_y),outer),fill=0,width=11 if round_rim else 9)
        draw.polygon(panel(*outer,radius*RADIUS,theta+np.pi),fill=0)
    return np.asarray(image)>127


def baseball_bat():
    image = Image.new('1',(SIZE,SIZE))
    first = np.array([48.,259.])
    last = np.array([266.,60.])
    along = last-first
    across = np.array([-along[1],along[0]])/np.linalg.norm(along)
    # Knob, handle, taper and rounded barrel in axial order.
    stations = np.array([0.,.012,.041,.052,.070,.32,.54,.67,.78,.935,.978,1.])
    widths = np.array([5.,10.,10.,7.,5.,6.,9.,15.,19.,21.,17.,7.])
    axis = first+stations[:,None]*along
    profile = widths[:,None]*across
    edges = np.concatenate((axis+profile,(axis-profile)[::-1]))
    ImageDraw.Draw(image).polygon([tuple(point) for point in edges],fill=1)
    return np.asarray(image)


def basketball(round_rim=False):
    v,u = np.indices((SIZE,SIZE),dtype=float)
    u,v = (u-CENTER)/RADIUS,(v-CENTER)/RADIUS
    angle = np.deg2rad(-17.)
    x,y = np.cos(angle)*u-np.sin(angle)*v,np.sin(angle)*u+np.cos(angle)*v
    rim = x*x+y*y <= 1
    arc = .46+.31*(1-y*y)
    seams = (np.abs(y)<.059)|(np.abs(np.abs(x)-arc)<.060)
    if round_rim:
        arc=.29+.30*(1-y*y)
        seams=((np.abs(y)<.091)|(np.abs(np.abs(x)-arc)<.085)) & (x*x+y*y<.80**2)
    return rim & ~seams


def question_mark():
    image=Image.new('L',(SIZE,SIZE))
    draw=ImageDraw.Draw(image)
    segments=[((71,99),(73,29),(218,24),(230,105)),
              ((230,105),(239,153),(150,148),(151,200))]
    time=np.linspace(0,1,40)[:,None]
    path=[]
    for start,control1,control2,end in np.asarray(segments,dtype=float):
        curve=((1-time)**3*start+3*(1-time)**2*time*control1+
               3*(1-time)*time**2*control2+time**3*end)
        path.extend(map(tuple,curve))
    width=34
    draw.line(path,fill=255,width=width,joint='curve')
    for x,y in (path[0],path[-1],(151,254)):
        r=width/2
        draw.ellipse((x-r,y-r,x+r,y+r),fill=255)
    return np.asarray(image)>127


def route_search(targets):
    """Find quarter-turn routes whose three sets of clear rays conflict less."""
    n=27
    domain=lattice(n)
    index=np.arange(len(domain))
    shape=np.stack([choices[0].ravel() for choices in aperture_choices(targets,n,widths=(.70,),shifts=(0,))])
    turns=tuple(product(range(3),(-1,0,1),(-1,1)))
    permutations={turn:np.ravel_multi_index((move(domain,n,turn)+n//2).T,(n,)*3) for turn in turns}
    plane=pixel_ids(domain,n)
    used=np.zeros((n,n),dtype=bool)
    used[3:-3,3:-3]=True
    used=used.ravel()

    def fit(positions,goals):
        rays=[plane[pose] for pose in positions]
        stock=~np.logical_or.reduce([goal[view] for goal,view in zip(goals,rays)])
        errors=[]
        for goal,view in zip(goals,rays):
            light=((np.bincount(view[stock],minlength=n*n)==0)&used)
            errors.append(np.count_nonzero(light&goal)/np.count_nonzero((light|goal)&used))
        return np.array(errors)

    # Rank the transition to the narrow bat first, then extend it to the second ball.
    actions=[]
    seen=set()
    for length in (1,2):
        for path in product(turns,repeat=length):
            picked=index
            for turn in path:
                picked=permutations[turn][picked]
            key=picked.tobytes()
            if key not in seen and not np.array_equal(index,picked):
                actions.append((path,picked))
                seen.add(key)
    preliminary=[]
    for path,pose in actions:
        grade=fit((index,pose),shape[:2])
        preliminary.append((grade.min()+.15*grade.mean(),path,pose))
    preliminary.sort(key=lambda row:row[0],reverse=True)
    finalists=[]
    for _,first,pose in preliminary[:36]:
        for second,piecewise in actions:
            scores=fit((index,pose,piecewise[pose]),shape)
            merit=.68*scores.min()+.32*scores.mean()-.006*(len(first)+len(second))
            finalists.append((merit,first,second,scores.tolist()))
    finalists.sort(key=lambda row:row[0],reverse=True)
    return finalists


def four_pose_routes(targets):
    """Search from the question mark through the three recognizable shapes."""
    n=27
    domain=lattice(n)
    index=np.arange(len(domain))
    pattern=[choice[0] for choice in aperture_choices(targets,n,widths=(.545,),shifts=(0,))]
    goals=np.asarray(pattern).reshape(4,-1)
    disks={i:ndimage.binary_fill_holes(pattern[i]).ravel() for i in (1,3)}
    details={i:mask&~goals[i] for i,mask in disks.items()}
    action=tuple(product(range(3),(-1,0,1),(-1,1)))
    permutations={turn:np.ravel_multi_index((move(domain,n,turn)+n//2).T,(n,)*3) for turn in action}
    plane=pixel_ids(domain,n)
    safe=np.zeros((n,n),dtype=bool)
    safe[3:-3,3:-3]=True
    safe=safe.ravel()
    transitions=[]
    seen={index.tobytes()}
    rng=np.random.default_rng(1738)
    longer=[tuple(action[j] for j in indexes) for indexes in rng.integers(0,len(action),(145,3))]
    paths=[*( (turn,) for turn in action),*product(action,repeat=2),*longer]
    for route in paths:
        next_pose=index
        for turn in route:
            next_pose=permutations[turn][next_pose]
        encoded=next_pose.tobytes()
        if encoded in seen:
            continue
        seen.add(encoded)
        transitions.append((route,next_pose))

    def inspect(views):
        field=~np.logical_or.reduce([mask[coords] for mask,coords in zip(goals,views)])
        scores=[]
        for i,(target,coords) in enumerate(zip(goals,views)):
            aperture=(np.bincount(coords[field],minlength=n*n)==0)&safe
            overlap=(aperture&target).sum()/((aperture|target)&safe).sum()
            if i in disks:
                overlap-=.55*(aperture&~disks[i]).sum()/(disks[i]&safe).sum()
                overlap-=.65*(aperture&details[i]).sum()/max(1,np.count_nonzero(details[i]&safe))
            scores.append(float(overlap))
        return scores

    frontier=[(0.,(),index,(plane,),[])]
    for step in range(1,len(targets)):
        staged=[]
        for _,previous,current,projections,_ in frontier:
            for route,twist in transitions:
                updated=twist[current]
                next_view=plane[updated]
                if any(np.array_equal(next_view,previous_view) for previous_view in projections):
                    continue
                views=(*projections,next_view)
                scores=inspect(views)
                paths=(*previous,route)
                merit=.57*min(scores)+.43*np.mean(scores)-.004*sum(map(len,paths))
                staged.append((merit,paths,updated,views,scores))
        staged.sort(key=lambda row:row[0],reverse=True)
        frontier=staged[:40]
    return [(float(merit),routes,scores) for merit,routes,_,_,scores in frontier]


def run(reference,camera,out,use_existing,round_opening=False,orthogonal_poses=False):
    out.mkdir(parents=True,exist_ok=True)
    source = out/'motifs.npz'
    previous = json.loads(reference.read_bytes())
    targets=np.stack((soccer_ball(round_opening),baseball_bat(),basketball(round_opening)))
    spec=dict(moves=previous['moves'],checkpoints=previous['checkpoints'],subjects=SUBJECTS)
    extra={}
    if round_opening:
        opening=question_mark()
        if orthogonal_poses:
            steps=(((1,-1,1),(1,1,-1)),((0,-1,1),(0,0,1),(0,1,1)),
                   ((2,-1,-1),(2,0,1),(2,1,1)))
            spec.update(aperture_shifts=[0,-9,-6,-3,3,6,9],
                        aperture_seeds=[[0,8,0,0],[0,48,0,0],[49,57,49,49],[0,0,0,0]])
        else:
            ranked=four_pose_routes(np.concatenate((opening[None],targets)))
            _,steps,_=ranked[0]
            (out/'route-search.json').write_text(json.dumps(ranked[:12],indent=2),encoding='utf-8')
            print('Four-pose route:',ranked[0],flush=True)
        lengths=[len(step) for step in steps]
        route=[move for step in steps for move in step]
        checkpoints=np.cumsum(lengths).tolist()
        holds=[0]*(len(route)+1)
        for pose,count in zip([0,*checkpoints],[32,23,23,28]):
            holds[pose]=count
        groups=lengths if orthogonal_poses else [1]*len(route)
        plan=dict(turn_groups=groups,frame_budget=[25 if orthogonal_poses else 17]*len(groups),hold_frames=holds,
                  arrival_frames=0,static_camera=True)
        spec.update(moves=route,checkpoints=checkpoints,motion_plan=plan,
                    opening_subject='Question mark',round_indices=[1,3],aperture_widths=[.595,.545,.50])
        extra['opening_target']=opening
    elif not use_existing:
        rankings=route_search(targets)
        _,first,second,_=rankings[0]
        # The initial configuration is one legal quarter turn before the first figure.
        route=[(2,1,1),*first,*second]
        checkpoints=[1,1+len(first),len(route)]
        holds=[0]*(len(route)+1)
        for pose,count in zip([0,*checkpoints],[26,22,22,26]):
            holds[pose]=count
        motion_plan=dict(turn_groups=[1]*len(route),frame_budget=[18]*len(route),
                         hold_frames=holds,arrival_frames=0,static_camera=True)
        spec.update(moves=route,checkpoints=checkpoints,motion_plan=motion_plan)
        print('Sports route:',rankings[0],flush=True)
        (out/'route-search.json').write_text(json.dumps(rankings[:20],indent=2),encoding='utf-8')
    source.with_suffix('.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    np.savez_compressed(source,targets=targets,**extra)
    carve(source,camera,out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('reference','camera','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--use-existing-route',action='store_true')
    parser.add_argument('--round-opening',action='store_true')
    parser.add_argument('--orthogonal-poses',action='store_true')
    args=parser.parse_args()
    if args.orthogonal_poses and not args.round_opening:
        parser.error('--orthogonal-poses requires --round-opening')
    run(args.reference,args.camera,args.out,args.use_existing_route,args.round_opening,args.orthogonal_poses)
