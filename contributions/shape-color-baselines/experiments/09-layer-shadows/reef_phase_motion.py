"""Evaluate staggered three-layer motions using actual per-layer wall projections."""

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from adaptive_motion import TILT, secondary_fraction
from cinematic_take import ease
from reef_gestures import SUBJECTS, panel
from reef_small_turns import regions
from render import e04, load_model, transform
from search import layer_mask, rotate


DEGREES = np.arange(-16,16.1,.5)
COUNTS = np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(axis=1)
AXIS = 1


def masks_by_slab(scene, mesh, bins, axis):
    samples=[]
    size=scene.light_size
    for active in bins:
        original=mesh[active].reshape(-1,3)
        indices=np.arange(len(original),dtype=np.int32).reshape(-1,4)
        triangles=indices[:,[0,1,2,0,2,3]].reshape(-1,3)
        layer=[]
        for angle in DEGREES:
            turned=rotate(original,axis,np.deg2rad(angle))
            depth,_=e04.rasterize(scene.light_coordinates(turned),triangles,size,size)
            layer.append((depth[::5,::5]<scene.wall).copy())
        samples.append(layer)
    return np.asarray(samples)


def wave(time, begin, finish, peak, second, tilt, recoil):
    """Rise into a stroke and recover through a smaller counterstroke."""
    time=np.clip((time-begin)/(finish-begin),0.,1.)
    curves=(
        tilt*ease(np.clip(time/peak,0,1)),
        tilt+(recoil-tilt)*ease(np.clip((time-peak)/(second-peak),0,1)),
        recoil*(1-ease(np.clip((time-second)/(1-second),0,1))),
    )
    return np.select((time<peak,time<second),curves[:2],curves[2])


def make_motion(t, amplitudes, gains, order, spread, recoil, style):
    angles=np.zeros((len(t),3))
    phases=[]
    for i,slab in enumerate(order):
        begin=spread*i*.5
        finish=.88+ .06*i if spread else 1.
        peak=(.34,.385,.433)[(style+i)%3] if spread else .365
        second=(.73,.79,.83)[i] if spread else .76
        amplitude=float(amplitudes[slab]*gains[slab])
        angles[:,slab]=wave(t,begin,finish,peak,second,amplitude,-recoil*amplitude)
        phases.append(dict(layer=slab-1,start=begin,peak=begin+(finish-begin)*peak,
                           rebound=begin+(finish-begin)*second,stop=finish,
                           outbound_degrees=amplitude,rebound_degrees=-recoil*amplitude))
    angles[-1,:]=0.
    return angles,phases


def lookup(library,ang):
    ang=np.rint((ang-DEGREES[0])/.5).astype(int).clip(0,len(DEGREES)-1)
    return library[np.arange(3)[:,None],ang.T]


def evaluate(compact,angles,reference,region_masks,zero):
    individual=lookup(compact,angles)
    sequence=np.bitwise_or.reduce(individual,axis=0)
    runs=COUNTS[sequence^reference].sum(axis=1)
    union=COUNTS[sequence|reference].sum(axis=1).clip(1)
    distance=runs/union
    shape=1-distance
    jumps=COUNTS[sequence[1:]^sequence[:-1]].sum(axis=1) / COUNTS[sequence[1:]|sequence[:-1]].sum(axis=1).clip(1)
    acceleration=np.abs(np.diff(jumps)).mean() if len(jumps)>1 else 0.
    region_shift=[]
    for region in region_masks:
        use=COUNTS[(sequence|reference)&region].sum(axis=1).clip(1)
        region_shift.append(float((COUNTS[(sequence^reference)&region].sum(axis=1)/use).max()))
    contribution=[]
    for i in range(3):
        others=individual[np.arange(3)!=i]
        rest=others[0]|others[1]|zero[i]
        contribution.append(float((COUNTS[sequence^rest].sum(axis=1)/union).max()))
    return dict(minimum_match=float(shape.min()),mean_movement=float(distance.mean()),
                peak_movement=float(distance.max()),p95_frame_change=float(np.quantile(jumps,.95)),
                peak_frame_change=float(jumps.max()),change_acceleration=float(acceleration),
                regions_peak=region_shift,independent_slab_change=contribution)


def evaluate_images(library,angles):
    return np.any(lookup(library,angles),axis=0)


def rank(row,baseline):
    move=row['mean_movement']
    reference=baseline['mean_movement']
    # Keep enough movement, with rewards for continuity and a believable counterpart.
    travel_penalty=max(0.,reference*.88-move)
    shape_penalty=max(0.,.76-row['minimum_match'])
    dominance=max(0.,.032-min(row['independent_slab_change']))
    return float(.40*min(move,reference*1.2)+.12*min(row['regions_peak'])
                 -.84*row['p95_frame_change']-.62*row['change_acceleration']
                 -1.8*travel_penalty-.87*shape_penalty-1.4*dominance)


def layer_sampler(scene,face,tags,axis,subject):
    slab=[layer_mask(tags,scene.n,axis,i) for i in (-1,0,1)]
    library=masks_by_slab(scene,face,slab,axis)
    packed=np.packbits(library.reshape(3,len(DEGREES),-1),axis=2)
    zero=packed[:,len(DEGREES)//2]
    still=np.bitwise_or.reduce(zero,axis=0)
    bit_ref=np.any(library[:,len(DEGREES)//2],axis=0)
    regions_mask=[np.packbits(z.ravel()) for z in regions(bit_ref,subject)]
    return library,(packed,still,regions_mask,zero),bit_ref


def score_poses(sample,base,to_test,seed,wide):
    library,(packed,still,regions_mask,zero),bit_ref=sample
    t=np.linspace(1/len(to_test),1,len(to_test))
    rng=np.random.default_rng(seed)
    gains=to_test[np.argmax(np.abs(to_test),axis=0),np.arange(3)]
    quiet=np.flatnonzero(np.abs(gains)<.1)
    if len(quiet):
        gains[quiet]=np.sign(gains[np.argmax(abs(gains))])*6.5
    profiles=[gains]
    if wide:
        # Sweep the least expressive slab farther and allow an opposite lead.
        influence=[]
        for j in range(3):
            scan=np.zeros((len(DEGREES),3))
            scan[:,j]=DEGREES
            result=evaluate(packed,scan,still,regions_mask,zero)
            influence.append(result['independent_slab_change'][j])
        quietest=int(np.argmin(influence))
        for amount in (-14.,14.):
            branch=gains.copy()
            branch[quietest]=amount
            profiles.append(branch)
    found=[]
    for gains in profiles:
        for order in permutations(range(3)):
            for style in range(3):
                for spread in (.135,.20,.28):
                    for _ in range(4):
                        tweaks=rng.uniform(.62,1.09,3)
                        fresh,phase=make_motion(t,gains,tweaks,order,spread,float(rng.uniform(.53,.85)),style)
                        stats=evaluate(packed,fresh,still,regions_mask,zero)
                        separate=min(stats['independent_slab_change'])
                        merit=rank(stats,base)+.9*min(separate,.05)
                        found.append((merit,fresh,phase,stats))
    checked=[]
    for merit,fresh,phase,stats in sorted(found,key=lambda x:x[0],reverse=True)[:18]:
        actual=evaluate_images(library,fresh)
        detached=max(float(secondary_fraction(mask)) for mask in actual[::3])
        stats['maximum_detached_fraction']=detached
        if not np.array_equal(actual[-1],bit_ref):
            raise RuntimeError('A selected motion must close in the same projection')
        checked.append((merit-1.35*max(0.,detached-.035),fresh,phase,stats,actual))
    return max(checked,key=lambda entry:entry[0])


def axis_seed(sample,length):
    _,(packed,still,regions_mask,zero),_=sample
    gains=[]
    for layer in range(3):
        options=[]
        for angle in (-13.,-10.,-7.,7.,10.,13.):
            single=np.zeros((2,3))
            single[1,layer]=angle
            stats=evaluate(packed,single,still,regions_mask,zero)
            drift=stats['peak_movement']
            options.append((min(drift,.14)-1.5*max(0,drift-.21),angle))
        gains.append(max(options)[1])
    return np.tile(gains,(length,1))


def solve(scene,face,tags,subject,existing,out,expand=False):
    base_sample=layer_sampler(scene,face,tags,AXIS,subject)
    base_library,(packed,still,regions_mask,zero),bit_ref=base_sample
    count=len(existing['fractions'])
    angles=np.zeros((count,3))
    for i,(axis,level,sign) in enumerate(existing['turns']):
        if axis!=AXIS:
            raise ValueError('The control must use the common depth axis')
        angles[:,level+1]=90*sign*np.asarray(existing['fractions'])[:,i]
    prior_eval=evaluate(packed,angles,still,regions_mask,zero)
    seed=4911+SUBJECTS.index(subject)
    initial=score_poses(base_sample,prior_eval,angles,seed,expand)
    stack=[(AXIS,base_sample,initial)]
    if expand and min(initial[3]['independent_slab_change'])<.025:
        for other_axis in (2,0):
            additional=layer_sampler(scene,face,tags,other_axis,subject)
            next_=score_poses(additional,prior_eval,axis_seed(additional,count),seed+other_axis,False)
            stack.append((other_axis,additional,next_))
    axis,sample,chosen=max(stack,key=lambda row:row[2][0])
    _,fresh,phase,stats,actual=chosen
    library,(packed,still,regions_mask,zero),_=sample
    t=np.linspace(1/count,1,count)
    together_angles=np.empty_like(fresh)
    for zone in phase:
        together_angles[:,zone['layer']+1]=wave(t,0.,1.,.365,.76,zone['outbound_degrees'],zone['rebound_degrees'])
    together=evaluate(packed,together_angles,still,regions_mask,zero)
    speeds=np.max(np.abs(np.diff(np.vstack((np.zeros(3),fresh)),axis=0)),axis=0)*24
    for zone in phase:
        zone['peak_degrees_per_second']=float(speeds[zone['layer']+1])
    picks=np.linspace(2,len(t)-4,5).round().astype(int)
    panel([
        ('Two layers / control',evaluate_images(base_library,angles)[picks]),
        ('Three layers / together',evaluate_images(library,together_angles)[picks]),
        ('Three layers / staggered',actual[picks]),
    ],out/f'{subject}.jpg')
    return axis,fresh,dict(axis=axis,two_layers=prior_eval,three_synchronized=together,
                           three_staggered=stats,phase=phase)


def run(model,camera,control,out,pick=None):
    info,scene,tags,_,_=load_model(model,.055,(320,180),1,.62,'gallery',signed=True,
                                   tilt=TILT,protect_thin=True,framing=camera)
    plan=json.loads(control.read_bytes())
    source={g['pose']:g for g in plan['gestures']}
    physical_faces,normals=scene.faces,scene.normal
    existing_plan=out/'three-layer-plan.json'
    existing_profiles=out/'profiles.json'
    output=({g['pose']:g for g in json.loads(existing_plan.read_bytes())['gestures']}
            if pick and existing_plan.is_file() else {})
    report=json.loads(existing_profiles.read_bytes()) if pick and existing_profiles.is_file() else {}
    out.mkdir(exist_ok=True,parents=True)
    for k in range(len(info['moves'])+1):
        if k in source and (pick is None or pick==SUBJECTS[info['checkpoints'].index(k)]):
            name=SUBJECTS[info['checkpoints'].index(k)]
            axis,degrees,summary=solve(scene,physical_faces,tags,name,source[k],out,expand=name=='boat')
            output[k]=dict(pose=k,turns=[[axis,level,1] for level in (-1,0,1)],
                           fractions=(degrees/90).tolist())
            report[name]=summary
            (out/'profiles.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(name,summary,flush=True)
        if k==len(info['moves']):
            break
        axis,layer,sign=info['moves'][k]
        active=layer_mask(tags,scene.n,axis,layer)
        physical_faces,normals=transform(physical_faces,normals,active,axis,sign*np.pi/2)
        tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    (out/'three-layer-plan.json').write_text(json.dumps(dict(plan,gestures=[output[i] for i in sorted(output)]),
                                                        indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','camera','control','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--pick',choices=SUBJECTS)
    a=parser.parse_args()
    run(a.model,a.camera,a.control,a.out,a.pick)

