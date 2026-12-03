"""Render a real common axle and compare its cast shadow with the bare objects."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from export_relief import inspect
from render import Scene, load_model, transform
from search import layer_mask, metrics


def tube(start,end,radius,sides=40):
    start,end = np.asarray(start,dtype=float),np.asarray(end,dtype=float)
    direction = end-start
    direction /= np.linalg.norm(direction)
    helper = np.eye(3)[np.argmin(np.abs(direction))]
    one = np.cross(direction,helper)
    one /= np.linalg.norm(one)
    two = np.cross(direction,one)
    angle = np.arange(sides)*2*np.pi/sides
    edge = np.cos(angle)[:,None]*one+np.sin(angle)[:,None]*two
    neighbors = np.roll(edge,-1,axis=0)
    a,b = start+radius*edge,start+radius*neighbors
    c,d = end+radius*edge,end+radius*neighbors
    bottom = np.broadcast_to(start,a.shape)
    top = np.broadcast_to(end,a.shape)
    triangles = np.concatenate((np.stack((a,b,c),axis=1),np.stack((b,d,c),axis=1),
                                np.stack((bottom,b,a),axis=1),np.stack((top,c,d),axis=1)))
    middle = edge+neighbors
    middle /= np.linalg.norm(middle,axis=1,keepdims=True)
    normals = np.concatenate((middle,middle,np.broadcast_to(-direction,middle.shape),
                              np.broadcast_to(direction,middle.shape)))
    return triangles[:,[0,1,2,2]],normals


def stands(n,span,radius,wall,slope):
    end = max(.60*n,span+.075*n)
    axle = tube((0,-.63*n,0),(0,end,0),radius)
    cuff = tube((0,end-.043*n,0),(0,end+.026*n,0),radius*1.68)
    rear = end+.018*n
    arm = tube((0,rear,0),(.21*n,rear,-.26*n),radius*1.38)
    pole = tube((.21*n,rear,-.24*n),(.21*n,rear,-.76*n),radius*1.48)
    base = tube((.21*n,rear,-.80*n),(.21*n,rear,-.75*n),n*.078)
    tail = wall+.08*n-end
    anchored = tube((0,end-.001*n,0),(tail*slope[0],end+tail,tail*slope[1]),radius*.99)
    return {'none':None,'axis':axle,
            'mounted':tuple(np.concatenate(part) for part in zip(axle,cuff,arm,pole,base)),
            'wall-backed':tuple(np.concatenate(part) for part in zip(axle,anchored))}


def run(model,out,tilt,surface,smooth,clearance,size,radius):
    info,scene,tags,_,targets = load_model(model,clearance,size,2,smooth,'gallery',
                                          slab_relief=surface=='relief',solid_slabs=surface=='solid',
                                          protect_thin=surface=='solid',soft_normals=True,tilt=tilt,
                                          penumbra=.29)
    n = scene.n
    faces,normals = scene.faces,scene.normal
    symmetry = []
    intervals = []
    for slab in (-1,0,1):
        use = layer_mask(tags,n,1,slab)
        part = faces[use,:3]
        translated = part[:,:,[0,2,1]]
        symmetry.append(inspect(translated)['axis_open_radius_mm'])
        intervals.append([float(part[...,1].min()),float(part[...,1].max())])
    minimum = min(symmetry)
    assert minimum>radius and all(a[1]<b[0] for a,b in zip(intervals,intervals[1:]))
    supported = stands(n,intervals[2][1],radius,scene.wall,scene.light_slope)
    snapshots = Image.new('RGB',(440*len(supported),277*len(targets)+27),'#1e2529')
    labels = ImageDraw.Draw(snapshots)
    out.mkdir(parents=True,exist_ok=True)
    audits = []
    for i in range(len(info['moves'])+1):
        if i in info['checkpoints']:
            k = info['checkpoints'].index(i)
            row = {}
            for j,(tag,fixture) in enumerate(supported.items()):
                mesh = faces if fixture is None else np.concatenate((faces,fixture[0]))
                normal = normals if fixture is None else np.concatenate((normals,fixture[1]))
                materials = scene.color if fixture is None else np.r_[scene.color,np.full(len(fixture[0]),2)]
                stage = Scene(n,mesh,normal,materials,size,2,'gallery',penumbra=.29,tilt=tilt)
                stage.prepare_satin()
                frame = stage.render(mesh,normal)
                shadow = stage.wall_mask()
                if j==0:
                    reference = shadow
                added = shadow&~reference
                assert not (reference&~shadow).any()
                row[tag] = dict(target_iou=float(metrics(shadow[None],targets[k][None])[0]),
                                additional_blocked_pixels=int(added.sum()),
                                extra_target_spill=int((added&~targets[k]).sum()))
                frame.save(out/f'{tag}-{k}.png')
                snapshots.paste(frame.resize((432,243),Image.Resampling.LANCZOS),(4+j*440,28+k*277))
                if k==0:
                    labels.text((7+j*440,8),tag,fill='#ebd9bd')
            audits.append(row)
        if i<len(info['moves']):
            axis,level,sign = info['moves'][i]
            assert axis==1
            moving = layer_mask(tags,n,axis,level)
            faces,normals = transform(faces,normals,moving,axis,sign*np.pi/2)
    snapshots.save(out/'spindle.jpg',quality=94)
    result = dict(axis_open_radius_grid_units=symmetry,shaft_radius_grid_units=radius,
                  radial_clearance_grid_units=minimum-radius,depth_intervals=intervals,
                  continuous_depth_separation=min(b[0]-a[1] for a,b in zip(intervals,intervals[1:])),
                  exact_mesh_fixtures_added=True,moves=info['moves'],tilt=tilt,views=audits)
    (out/'spindle.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--tilt',type=float,nargs=2,default=(0.,0.))
    p.add_argument('--surface',choices=('relief','solid'),default='solid')
    p.add_argument('--smooth',type=float,default=.40)
    p.add_argument('--clearance',type=float,default=.18)
    p.add_argument('--size',type=int,nargs=2,default=(840,472))
    p.add_argument('--radius',type=float,default=1.24)
    opt = p.parse_args()
    run(opt.model,opt.out,opt.tilt,opt.surface,opt.smooth,opt.clearance,tuple(opt.size),opt.radius)
