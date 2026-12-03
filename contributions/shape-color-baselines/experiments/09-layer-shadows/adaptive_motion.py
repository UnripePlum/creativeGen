"""Find a rotation clock that avoids sudden changes on the physical wall."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

from cinematic_take import ease
from render import e04,load_model,transform
from search import layer_mask,rotate


COUNTS = (24,11,11,12,11,12,13)
TILT = (.65,.55)


def wall_change(before, after):
    return np.count_nonzero(before^after)/max(1,np.count_nonzero(before|after))


def secondary_fraction(mask):
    joined = ndimage.binary_closing(mask,iterations=2)|mask
    groups,count = ndimage.label(joined,np.ones((3,3),dtype=bool))
    if not count:
        return 0.
    sizes = np.bincount(groups[mask],minlength=count+1)[1:]
    mass = int(sizes.sum())
    return (mass-sizes.max())/max(1,mass)


def cast(scene,body,active,axis,sign,part,fixed):
    if part:
        body,_ = transform(body,scene.normal,active,axis,sign*part*np.pi/2)
    coordinates = scene.light_coordinates(body.reshape(-1,3))
    dims = (scene.light_size,)*2
    if fixed is None:
        depth,_ = e04.rasterize(coordinates,scene.tri,*dims)
    else:
        indices,static,_ = fixed
        depth,_ = scene.raster_with_fixed(coordinates,indices,static,*dims)
    return depth<scene.wall


def sample(scene, body, active, axis, sign, values, fixed, count_islands=False):
    masks = [cast(scene,body,active,axis,sign,value,fixed) for value in values]
    differences = [wall_change(a,b) for a,b in zip(masks,masks[1:])]
    islands = [secondary_fraction(a) for a in masks] if count_islands else []
    return dict(angles=np.asarray(values).tolist(),wall_change=differences,secondary_fraction=islands)


def motion_timing(study, weights, island_weight, count):
    angles = np.asarray(study['angles'])
    measure = ndimage.gaussian_filter1d(np.asarray(study['wall_change']),2.0)
    optical_density = measure/measure.mean()
    parts = np.asarray(study['secondary_fraction'])
    islands = ndimage.gaussian_filter1d((parts[1:]+parts[:-1])*.5,1.5)
    density = (1-weights)+weights*optical_density
    density /= 1+island_weight*np.minimum(.35,islands)
    arc = np.r_[0,density.cumsum()]
    arc /= arc[-1]
    even_time = ease(np.linspace(0,1,count+2))
    return np.clip(PchipInterpolator(arc,angles)(even_time),0,1)


def summary(measures):
    steps = np.asarray([speed for record in measures for speed in record['wall_change']])
    sizes = np.asarray([size for record in measures for size in record['secondary_fraction'][1:-1]])
    angles = np.concatenate([np.diff(record['angles'])*90 for record in measures])
    acceleration = np.concatenate([np.diff(record['angles'],2)*90 for record in measures])
    return dict(p95_wall_change=float(np.quantile(steps,.95)), peak_wall_change=float(steps.max()),
                mean_wall_change=float(steps.mean()),mean_secondary_area=float(sizes.mean()),
                peak_degrees_per_frame=float(angles.max()),peak_accel_degrees_per_frame2=float(abs(acceleration).max()))


def predicted_change(scan, angles):
    pixels=np.r_[0.,np.cumsum(scan['wall_change'])]
    arc=np.interp(angles,scan['angles'],pixels)
    return np.diff(arc)


def balance_budget(guides):
    lower=[19,8,8,8,8,8,8]
    upper=[30,22,22,22,22,22,22]
    curves=[{count:motion_timing(scan,.59,0.,count) for count in range(low,high+1)}
            for scan,low,high in zip(guides,lower,upper)]
    costs=[{count:np.sum((predicted_change(scan,angles)/.22)**6)
            for count,angles in item.items()} for scan,item in zip(guides,curves)]
    choices={0:(0.,[])}
    total=sum(COUNTS)
    for options in costs:
        following={}
        for prior,(value,route) in choices.items():
            for count,cost in options.items():
                used=prior+count
                if used<=total and (used not in following or value+cost<following[used][0]):
                    following[used]=(value+cost,[*route,count])
        choices=following
    selected=choices[total][1]
    return [curves[i][count] for i,count in enumerate(selected)]


def render_chart(results, out):
    colors = dict(zip(results,('#cca374','#73cec6','#a8b6e4','#f0c5d9','#b7c38c')))
    width,height = 1060,678
    image=Image.new('RGB',(width,height),'#162027')
    draw=ImageDraw.Draw(image)
    draw.text((34,24),'How fast the wall image changes between consecutive movie frames',fill='#f2e7d4')
    for i,(key,color) in enumerate(colors.items()):
        x=476+109*i
        draw.line((x,31,x+25,31),fill=color,width=3)
        draw.text((x+32,25),key,fill='#f2e7d4')
    max_value = max(value['summary']['peak_wall_change'] for value in results.values())
    for i in range(len(COUNTS)):
        start = 57+i*86
        draw.text((33,start+30),f'Turn {i+1}',fill='#f2e7d4')
        for limit in (start+5,start+68):
            draw.line((100,limit,width-42,limit),fill='#435159',width=1)
        for name,payload in results.items():
            series=payload['turns'][i]['wall_change']
            pts=[(100+j*(width-145)/(len(series)-1),start+68-63*value/max_value) for j,value in enumerate(series)]
            draw.line(pts,fill=colors[name],width=2)
    image.save(out/'wall-speed.png')


def run(model, framing, out, resolution):
    info,scene,tag,_,_ = load_model(model,.055,(320,180),1,.62,'gallery',signed=True,tilt=TILT,
                                   protect_thin=True,framing=framing)
    if len(info['moves'])!=len(COUNTS):
        raise ValueError('This timing study expects the Tides seven-turn route')
    initial_tags=tag.copy()
    body,normal = scene.faces,scene.normal
    scan_angles = np.linspace(0,1,resolution)
    trials = {key:[] for key in ('ease','flow','glance')}
    guides=[]
    for turn,((axis,layer,sign),count) in enumerate(zip(info['moves'],COUNTS),1):
        movable=layer_mask(tag,scene.n,axis,layer)
        fixed=scene.fixed_piece_buffers(body,movable)
        scan=sample(scene,body,movable,axis,sign,scan_angles,fixed,True)
        guides.append(scan)
        curves={'ease':ease(np.linspace(0,1,count+2)),
                'flow':motion_timing(scan,.70,0.,count),
                'glance':motion_timing(scan,.61,3.9,count)}
        for name,curve in curves.items():
            held=sample(scene,body,movable,axis,sign,curve,fixed,True)
            trials[name].append(held)
        body,normal=transform(body,normal,movable,axis,sign*np.pi/2)
        tag[movable]=np.rint(rotate(tag[movable],axis,sign*np.pi/2)).astype(tag.dtype)
        print('Measured',turn,'turns',flush=True)
    layout=balance_budget(guides)
    body,normal=scene.faces,scene.normal
    tag=initial_tags
    trials['balanced']=[]
    for (axis,layer,sign),angles in zip(info['moves'],layout):
        movable=layer_mask(tag,scene.n,axis,layer)
        fixed=scene.fixed_piece_buffers(body,movable)
        trial=sample(scene,body,movable,axis,sign,angles,fixed,True)
        trials['balanced'].append(trial)
        body,normal=transform(body,normal,movable,axis,sign*np.pi/2)
        tag[movable]=np.rint(rotate(tag[movable],axis,sign*np.pi/2)).astype(tag.dtype)
    output={key:dict(summary=summary(turns),turns=turns) for key,turns in trials.items()}
    reference=output['ease']['summary']
    valid=[name for name in ('flow','glance','balanced') if
           output[name]['summary']['peak_degrees_per_frame']<=1.22*reference['peak_degrees_per_frame'] and
           output[name]['summary']['peak_accel_degrees_per_frame2']<=1.5*reference['peak_accel_degrees_per_frame2']]
    options=['ease',*valid]
    def preference(name):
        arm=output[name]['summary']
        return arm['p95_wall_change']+.42*arm['peak_wall_change']+.64*arm['mean_secondary_area']
    chosen=min(options,key=preference)
    report=dict(selected=chosen,curves=output,scan=guides,wall_sample_resolution=[scene.light_size]*2,
                angular_caps=(1.22,1.5),selection='p95 wall change + .42 × peak change + .64 × secondary area')
    out.mkdir(parents=True,exist_ok=True)
    (out/'timing-comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    for name,turns in trials.items():
        spec=dict(mode=name,angles=[step['angles'][1:-1] for step in turns],
                  frame_budget=[len(step['angles'])-2 for step in turns])
        (out/f'{name}.json').write_text(json.dumps(spec,indent=2),encoding='utf-8')
    render_chart(output,out)
    print({'selected':chosen,**{key:payload['summary'] for key,payload in output.items()}},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('framing',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--measure',type=int,default=55)
    a=p.parse_args()
    run(a.model,a.framing,a.out,a.measure)
