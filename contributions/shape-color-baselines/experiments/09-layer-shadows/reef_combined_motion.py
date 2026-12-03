"""Combine the Reef layer gestures with distinct whole-object movements."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from adaptive_motion import TILT
from cinematic_take import ease, hold_gestures, keys, place
from reef_gestures import SUBJECTS
from reef_whole_object_motion import frame_clearance, pulse
from render import load_model, transform
from search import layer_mask, rotate


def smooth_keys(time, stops, values):
    indices = np.searchsorted(stops,time,side='right').clip(1,len(stops)-1)
    start, end = indices-1, indices
    values = np.asarray(values)
    stops = np.asarray(stops)
    mix = ease((time-stops[start])/(stops[end]-stops[start]))
    return values[start]+(values[end]-values[start])*mix


def whole_curve(bank, offset, beam_axis):
    angles = Rotation.from_rotvec(np.deg2rad(bank[:,None])*beam_axis).as_euler('xyz',degrees=True)
    return np.column_stack((angles,offset))


def wave_motion(t, beam_axis):
    swell = pulse(t,.015,.31,.62)
    following = pulse(t,.40,.745,1.)
    retreat = pulse(t,.275,.52,.77)
    bank = -7.2*swell+3.4*retreat-6.6*following
    offset = np.column_stack((
        -.103*swell+.045*retreat-.085*following,
        -.027*swell+.020*retreat-.029*following,
        .098*swell-.029*retreat+.079*following,
    ))
    # The depth layers crest and release in succession during each swell.
    stroke = np.column_stack((
        6.3*pulse(t,.015,.25,.49)-2.6*pulse(t,.28,.53,.73)+5.5*pulse(t,.48,.68,.93),
        5.0*pulse(t,.10,.36,.61)-2.1*pulse(t,.43,.61,.82)+4.2*pulse(t,.56,.77,.99),
        -5.0*pulse(t,.19,.44,.68)+2.2*pulse(t,.51,.69,.83)-3.9*pulse(t,.64,.855,1.),
    ))
    return stroke/90,whole_curve(bank,offset,beam_axis)


def whale_motion(t, reference, beam_axis):
    beats = [0.,.16,.245,.428,.465,.635,.77,1.]
    height = smooth_keys(t,beats,[0.,-.176,-.176,.265,.253,-.229,-.229,0.])
    x = smooth_keys(t,beats,[0.,.018,.018,-.048,-.072,-.119,-.111,0.])
    y = smooth_keys(t,beats,[0.,-.016,-.016,.028,.033,-.013,-.013,0.])
    # The resting shadow points nose-up. Let the whale straighten at contact
    # and lead with its head once it is under the implied surface.
    pitch_beats = [0.,.10,.18,.245,.34,.425,.55,.625,.70,.77,1.]
    bank = smooth_keys(t,pitch_beats,[0.,-28.,-43.,-30.,12.,-12.,-54.,-64.,-81.,-73.,0.])
    local_clock = smooth_keys(t,beats,[0.,.07,.14,.39,.49,.72,.88,1.])
    source = np.linspace(0,1,len(reference))
    stroke = np.column_stack([np.interp(local_clock,source,column) for column in reference.T])
    return stroke*np.array([.86,1.05,1.12]),whole_curve(bank,np.column_stack((x,y,height)),beam_axis)


def boundary(vertices):
    points = vertices.reshape(-1,3)
    return points[ConvexHull(points).vertices]


def gesture_geometry(parts, turns, stroke):
    """Use the hull of each rigid layer for exact framing extrema."""
    return [np.concatenate([rotate(part,axis,sign*value*np.pi/2)
                            for part,(axis,_,sign),value in zip(parts,turns,values)])
            for values in stroke]


def check_shot(scene, vertices, rigid):
    rows = [frame_clearance(scene,frame,values[None,:]) for frame,values in zip(vertices,rigid)]
    return {key:min(row[key] for row in rows) for key in rows[0]}


def run(model, camera, local_path, whole_path, out):
    info, scene, tags, _, _ = load_model(model,.055,(960,540),1,.62,'gallery',signed=True,
                                         tilt=TILT,protect_thin=True,framing=camera)
    framing = json.loads(camera.read_bytes())
    plan = json.loads(local_path.read_bytes())
    local = hold_gestures(plan,info['checkpoints'])
    whole = hold_gestures(json.loads(whole_path.read_bytes()),info['checkpoints'])
    mesh,normals = scene.faces,scene.normal
    shots = []
    for pose in range(len(info['moves'])+1):
        if pose in local:
            subject = SUBJECTS[info['checkpoints'].index(pose)]
            turns, reference, _ = local[pose]
            if subject == 'boat':
                stroke, rigid = reference.copy(),whole[pose][2].copy()
            else:
                t = np.linspace(0,1,64)
                if subject == 'wave':
                    stroke, rigid = wave_motion(t,-scene.light_vector)
                else:
                    stroke, rigid = whale_motion(t,reference,-scene.light_vector)
            stroke[[0,-1]] = 0
            rigid[[0,-1]] = 0
            masks = [layer_mask(tags,scene.n,axis,level) for axis,level,_ in turns]
            if not np.logical_or.reduce(masks).all():
                raise ValueError('Framing requires the complete body across the three layer hulls')
            vertices = gesture_geometry([boundary(mesh[mask]) for mask in masks],turns,stroke)
            shots.append((pose,subject,turns,stroke,rigid,vertices))
        if pose == len(info['moves']):
            break
        axis,level,sign = info['moves'][pose]
        active = layer_mask(tags,scene.n,axis,level)
        mesh,normals = transform(mesh,normals,active,axis,sign*np.pi/2)
        tags[active] = np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)

    for extra_span in (0.,.085,.17,.255,.34):
        for lift in (0.,.055,-.055,.11,-.11):
            candidate = dict(framing,center_z_widths=framing['center_z_widths']+lift,
                             view_height_widths=framing['view_height_widths']+extra_span)
            place(scene,keys(candidate))
            margins = [check_shot(scene,vertices,rigid) for _,_,_,_,rigid,vertices in shots]
            if all(min(row['body_margin_px'],row['shadow_margin_px'])>=18 and row['floor_gap']>0 for row in margins):
                break
        else:
            continue
        break
    else:
        raise RuntimeError('The combined layer and whole-object motions do not fit one fixed camera')

    plan['static_camera'] = True
    plan['gestures'] = [dict(pose=pose,turns=turns,fractions=stroke.tolist(),rigid=rigid.tolist())
                        for pose,_,turns,stroke,rigid,_ in shots]
    hold_gestures(plan,info['checkpoints'])
    report = dict(camera_lift_widths=lift,extra_view_height_widths=extra_span,scenes={})
    for (_,subject,_,stroke,rigid,_),view in zip(shots,margins):
        height = rigid[:,5]
        report['scenes'][subject] = dict(view,frames=len(rigid),vertical_min=float(height.min()),
                                        vertical_max=float(height.max()),
                                        max_rise_widths_per_second=float(np.diff(height).max()*24),
                                        max_drop_widths_per_second=float(-np.diff(height).min()*24),
                                        local_angle_ranges_degrees=(90*np.ptp(stroke,axis=0)).tolist())
        print(subject,report['scenes'][subject],flush=True)
    print('Camera adjustment (lift, wider field):',lift,extra_span,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    for filename,data in (('motion-plan.json',plan),('frame.json',candidate),('framing-check.json',report)):
        (out/filename).write_text(json.dumps(data,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model','camera','local','whole','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.model,args.camera,args.local,args.whole,args.out)
