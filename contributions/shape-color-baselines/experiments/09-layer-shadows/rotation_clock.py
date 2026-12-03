"""Reduce jumps in the wall image with a bounded angular velocity and acceleration."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.optimize import LinearConstraint,minimize

from adaptive_motion import COUNTS,TILT,render_chart,sample,summary
from cinematic_take import ease
from render import load_model,transform
from search import layer_mask,rotate


def matrices(n):
    identity=np.eye(n+2)
    first=np.diff(identity,axis=0)
    second=np.diff(identity,axis=0,n=2)
    return (first[:,1:-1],first[:,-1]),(second[:,1:-1],second[:,-1])


def solver(scan,count,max_step,max_accel,power,fragment_weight):
    (v,add_v),(a,add_a)=matrices(count)
    ticks=np.linspace(0.,1.,count+2)
    initial=ease(ticks)
    shape=np.r_[0.,np.cumsum(ndimage.gaussian_filter1d(scan['wall_change'],1.5))]
    signal=PchipInterpolator(scan['angles'],shape)
    slope=signal.derivative()
    fragment=PchipInterpolator(scan['angles'],ndimage.gaussian_filter1d(scan['secondary_fraction'],1.5))
    fragment_angular_change=fragment.derivative()
    ceiling=np.full(len(v),max_step)
    ceiling[[0,-1]]=max_step*.40
    constraints=[LinearConstraint(v,.0001-add_v,ceiling-add_v),LinearConstraint(a,-max_accel-add_a,max_accel-add_a)]

    def objective(x):
        bounded=np.r_[0.,x,1.].clip(0,1)
        optical=signal(bounded)
        change=np.diff(optical)
        jerk=a@x+add_a
        islands=fragment(bounded[1:-1])/.12
        loss=float(((change/.22)**power).sum()+17.*(jerk*jerk).sum()+fragment_weight*(islands*islands).sum())
        rate=power*(change/.22)**(power-1)/.22
        analytic=(v.T@rate)*slope(bounded[1:-1])+34.*a.T@jerk
        analytic+=2.*fragment_weight*islands*fragment_angular_change(bounded[1:-1])/.12
        return loss,analytic

    solved=minimize(objective,initial[1:-1],method='SLSQP',jac=True,constraints=constraints,
                    options=dict(maxiter=130,ftol=2e-7))
    curve=np.r_[0,solved.x,1]
    velocity=np.diff(curve)
    acceleration=np.diff(velocity)
    if (velocity<.00005).any() or (velocity>ceiling+3e-6).any() or (abs(acceleration)>max_accel+3e-6).any():
        return None
    if not np.isfinite(solved.fun):
        return None
    return float(solved.fun),curve


def schedule(scans,cap,accel,power,fragment_weight):
    required=sum(COUNTS)
    lower=[19,8,8,8,8,8,8]
    upper=[30,23,23,23,23,23,23]
    available={0:(0.,[])}
    for optical,minimum,maximum in zip(scans,lower,upper):
        solved=[(frames,each) for frames in range(minimum,maximum+1) for each in
                (solver(optical,frames,cap/90,accel/90,power,fragment_weight),) if each is not None]
        following={}
        for frames,(loss,curve) in solved:
            for used,(old,options) in available.items():
                current=used+frames
                candidate=old+loss
                if current<=required and (current not in following or following[current][0]>candidate):
                    following[current]=(candidate,[*options,curve])
        available=following
    if required not in available:
        raise ValueError('No motion plan fits the length and the angular limits.')
    return available[required][1]


def cast_plans(model,framing,plans):
    source,scene,tags,_,_=load_model(model,.055,(320,180),1,.62,'gallery',signed=True,tilt=TILT,
                                    protect_thin=True,framing=framing)
    routes={label:[] for label in plans}
    shape,norm=scene.faces,scene.normal
    for i,(axis,layer,sign) in enumerate(source['moves']):
        active=layer_mask(tags,scene.n,axis,layer)
        fixed=scene.fixed_piece_buffers(shape,active)
        for label,options in plans.items():
            routes[label].append(sample(scene,shape,active,axis,sign,options[i],fixed,True))
        shape,norm=transform(shape,norm,active,axis,sign*np.pi/2)
        tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    return routes


def run(model,camera,source,out):
    tracked=json.loads(source.read_bytes())
    curves={'ease':[ease(np.linspace(0,1,count+2)) for count in COUNTS]}
    setups={'flow':(11.8,3.65,6,0.),'glance':(12.25,4.05,9,0.),
            'less fragmented':(11.8,3.65,6,.42),'fast fragments':(12.25,4.05,6,1.25)}
    for label,(step,acceleration,power,weight) in setups.items():
        curves[label]=schedule(tracked['scan'],step,acceleration,power,weight)
        print(label,[len(group)-2 for group in curves[label]],flush=True)
    resolved=cast_plans(model,camera,curves)
    data={key:dict(turns=route,summary=summary(route)) for key,route in resolved.items()}
    def loss(key):
        value=data[key]['summary']
        return (value['p95_wall_change']+.39*value['peak_wall_change']+.64*value['mean_secondary_area']+
                .015*max(0,value['peak_degrees_per_frame']-11.3))
    result=min(data,key=loss)
    out.mkdir(parents=True,exist_ok=True)
    render_chart(data,out)
    for key,angles in curves.items():
        pattern=dict(mode=key,angles=[arm[1:-1].tolist() for arm in angles],frame_budget=[len(arm)-2 for arm in angles])
        (out/f'{key.replace(" ","-")}.json').write_text(json.dumps(pattern,indent=2),encoding='utf-8')
    (out/'wall-timing.json').write_text(json.dumps(dict(chosen=result,limits=setups,plans=data),indent=2),encoding='utf-8')
    print(json.dumps(dict(chosen=result,score={name:values['summary'] for name,values in data.items()})),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('wall',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.model,a.camera,a.wall,a.out)
