"""Build rounded depth volumes directly from the Currents curves."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from current_study import arm_path, axial_profile


def smooth_union(a,b,width):
    junction=np.maximum(0,width-abs(a-b))/width
    return np.maximum(a,b)+.25*width*junction**2


def swept_profile(x,z,n,layer,spec,profile):
    distance=spec['hub']*n-np.hypot(x,z)
    for arm in spec['arms']:
        u,v,spans=arm_path(arm,profile,layer,207)
        contour=np.full_like(distance,-2.*n)
        for center_x,center_z,radius in zip(u*n,-v*n,spans*n):
            at=radius-np.hypot(x-center_x,z-center_z)
            np.maximum(contour,at,out=contour)
        distance=smooth_union(distance,contour,.98)
    return distance


def lift_field(outline,x,z,y,n,layer,depth_scale,curve,bore):
    width=n//3
    bearing=np.arctan2(x,z)+layer*.78
    distance=np.hypot(x,z)
    lift=width*curve*np.sin(2*bearing)*(distance/(.45*n))**.64
    lift*=np.minimum(1.,distance/(.10*n))
    cross=depth_scale*(2.9+2.4*np.tanh(np.maximum(outline,0)/3.6))
    height=abs(y[None,:,None]-lift[:,None,:])
    normalized=height/np.maximum(cross[:,None,:],.25)
    shoulder=1.88*(1-np.sqrt(1.-np.clip(normalized,0.,1.)**2))
    field=np.minimum(outline[:,None,:]-shoulder,cross[:,None,:]-height)
    return np.minimum(field,distance[:,None,:]-bore).clip(-25,25).astype(np.float16)


def fields(n,entries,raw,depth_scale,curve,bore):
    width=n//3
    start=-np.array([n,width,n],dtype=np.float32)*.5-1
    dimensions=(n,width,n)
    axes=[np.arange((count+2)*2+1,dtype=np.float32)*.5+first for count,first in zip(dimensions,start)]
    x,z=np.meshgrid(axes[0],axes[2],indexing='ij')
    cuts,reference = [],[]
    for layer,spec in enumerate(entries):
        source = spec['source']
        if source=='analytic':
            profile=np.ones(28)
            sha=None
        else:
            file=raw/f'{source}.png'
            profile=axial_profile(file)
            if profile is None:
                raise ValueError(f'Could not extract the saved outline {source}')
            sha=hashlib.sha256(file.read_bytes()).hexdigest()
        outline=swept_profile(x,z,n,layer,spec,profile)
        cuts.append(lift_field(outline,x,z,axes[1],n,layer,depth_scale,curve,bore))
        reference.append(dict(stem=source,sha256=sha))
    return np.stack(cuts),reference


def run(model, raw, out, depth, curve, bore):
    source=json.loads(model.with_suffix('.json').read_bytes())
    sweep=json.loads(model.with_name('sweep.json').read_bytes())
    picked,=[entry for entry in sweep if entry['name']==model.stem]
    lattice,origins=fields(source['n'],picked['selected'],raw,depth,curve,bore)
    with np.load(model) as original:
        data={key:original[key] for key in original.files}
    design=dict(depth_scale=depth,axial_relief_scale=curve,bore_radius_grid_units=bore,half_grid_samples=list(lattice.shape),
                planar_contour_sources=origins,samples_per_curve=207)
    source['continuous_sections']=design
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**data,slab_fields=lattice)
    out.with_suffix('.json').write_text(json.dumps(source,indent=2),encoding='utf-8')
    print(json.dumps(design),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('raw',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--depth',type=float,default=1.)
    p.add_argument('--curve',type=float,default=.23)
    p.add_argument('--bore',type=float,default=2.06)
    a=p.parse_args()
    run(a.model,a.raw,a.out,a.depth,a.curve,a.bore)
