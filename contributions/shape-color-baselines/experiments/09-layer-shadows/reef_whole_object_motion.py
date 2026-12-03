"""Choreograph and frame three whole-object movements on the established Reef route."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from adaptive_motion import TILT
from cinematic_take import ease, hold_gestures, keys, place, rigid_frame
from reef_gestures import SUBJECTS
from render import load_model, transform
from search import layer_mask, rotate


def pulse(time, begin, crest, end):
    rising = ease(np.clip((time-begin)/(crest-begin), 0, 1))
    falling = ease(np.clip((end-time)/(end-crest), 0, 1))
    return rising * falling


def choreography(subject, frames, beam_axis):
    t = np.linspace(0, 1, frames)
    if subject == 'boat':
        envelope = np.sin(np.pi*t)**1.7
        swell = np.sin(4*np.pi*t-.66)
        bank = np.sin(4*np.pi*t+.52)
        bank_angle = -8.3*envelope*bank
        offset = np.column_stack((
            .049*envelope*np.sin(2*np.pi*t-.58), .022*envelope*bank,
            .073*envelope*(.3+.7*swell),
        ))
    elif subject == 'wave':
        splash = pulse(t,.055,.245,.515)
        recoil = pulse(t,.235,.535,.79)
        echo = pulse(t,.545,.705,1.)
        bank_angle = -10.4*splash+5.6*recoil-6.2*echo
        offset = np.column_stack((
            -.101*splash+.049*recoil-.062*echo,
            -.041*splash+.024*recoil-.022*echo,
            .089*splash-.030*recoil+.056*echo,
        ))
    elif subject == 'whale':
        u = np.clip((t-.135)/.70, 0, 1)
        jump = np.sin(np.pi*u)**1.55
        up = pulse(t,.03,.30,.63)
        down = pulse(t,.41,.735,.925)
        load = pulse(t,0,.113,.24)
        land = pulse(t,.78,.884,1)
        bank_angle = 14.2*up-14.8*down+3.2*land
        offset = np.column_stack((
            .029*load-.12*jump*(.64+.36*(2*u-1))-.025*land,
            .044*jump-.023*land,
            .273*jump-.030*load-.042*land,
        ))
    else:
        raise ValueError(f'Unknown subject: {subject}')
    rotations = Rotation.from_rotvec(np.deg2rad(bank_angle[:,None])*beam_axis)
    values = np.column_stack((rotations.as_euler('xyz',degrees=True),offset))
    values[[0,-1]] = 0
    return values


def frame_clearance(scene, vertices, curve):
    body_margin, shadow_margin, floor_gap = [], [], []
    beam = np.array([scene.light_slope[0], 1., scene.light_slope[1]])
    size = np.array((scene.width,scene.height))
    for values in curve:
        positions,_,_ = rigid_frame(vertices,None,None,values,scene.n)
        wall = positions + (scene.wall-positions[:,1,None])*beam
        floor_gap.append(positions[:,2].min()-scene.floor)
        for points, margins in ((positions,body_margin),(wall,shadow_margin)):
            xy = scene.view_coordinates(points)[:,:2]
            margins.append(float(min(xy.min(),(size-xy).min())))
    return dict(body_margin_px=min(body_margin), shadow_margin_px=min(shadow_margin),
                floor_gap=float(min(floor_gap)))


def run(model, camera, source, out):
    info, scene, tags, _, _ = load_model(model,.055,(960,540),1,.62,'gallery',signed=True,
                                         tilt=TILT,protect_thin=True,framing=camera)
    framing = json.loads(camera.read_bytes())
    plan = json.loads(source.read_bytes())
    reference = hold_gestures(plan,info['checkpoints'])
    shots = []
    mesh,normals = scene.faces,scene.normal
    for pose in range(len(info['moves'])+1):
        if pose in reference:
            subject = SUBJECTS[info['checkpoints'].index(pose)]
            count = len(reference[pose][1])
            motion = choreography(subject,count,-scene.light_vector)
            vertices = mesh.reshape(-1,3)
            # Rigid motion and perspective with positive depth attain viewport bounds on the hull.
            boundary = vertices[ConvexHull(vertices).vertices]
            shots.append((pose,subject,boundary,motion))
        if pose == len(info['moves']):
            break
        axis,layer,sign = info['moves'][pose]
        active = layer_mask(tags,scene.n,axis,layer)
        mesh,normals = transform(mesh,normals,active,axis,sign*np.pi/2)
        tags[active] = np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    for lift in (0.,.055,.11,.165,.22,.275):
        candidate = dict(framing,center_z_widths=framing['center_z_widths']+lift)
        place(scene,keys(candidate))
        views = [frame_clearance(scene,vertices,curve) for _,_,vertices,curve in shots]
        if all(min(view['body_margin_px'],view['shadow_margin_px'])>=18 and view['floor_gap']>0 for view in views):
            break
    else:
        raise RuntimeError('The whole-object motions do not fit one fixed camera')

    report = dict(camera_lift_widths=lift,scenes={})
    for (_,subject,_,curve),view in zip(shots,views):
        report['scenes'][subject] = dict(view,frames=len(curve),
                                       vertical_min=float(curve[:,5].min()),vertical_max=float(curve[:,5].max()),
                                       max_lateral_travel=float(np.ptp(curve[:,3])),
                                       tilt_range_degrees=np.ptp(curve[:,:3],axis=0).tolist())
        print(subject, report['scenes'][subject], flush=True)
    print('Fixed camera raised by cube widths:', lift, flush=True)
    plan['gestures'] = [dict(pose=pose,rigid=curve.tolist()) for pose,_,_,curve in shots]
    plan['static_camera'] = True
    hold_gestures(plan,info['checkpoints'])
    out.mkdir(parents=True,exist_ok=True)
    (out/'motion-plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    (out/'frame.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8')
    (out/'framing-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('model','camera','source','out'):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    run(args.model,args.camera,args.source,args.out)
