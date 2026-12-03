"""Steer Reef's projected whale along the tangent of its own path."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from adaptive_motion import TILT
from cinematic_take import hold_gestures, keys, place, rigid_frame
from reef_combined_motion import boundary, check_shot, gesture_geometry, smooth_keys, whole_curve
from render import load_model, transform
from search import layer_mask, rotate


def landmark(points, pixels, portion, low, high):
    inside = ((portion >= low) & (portion <= high)).all(axis=1)
    if not inside.any():
        raise ValueError('The resting whale lacks vertices at the anatomical landmark')
    center = np.median(pixels[inside],axis=0)
    closest = np.argsort(np.linalg.norm(pixels-center,axis=1))[:32]
    return points[closest],closest


def anchored_points(scene, mesh, masks):
    points = mesh.reshape(-1,3)
    pixels = scene.light_coordinates(points)[:,:2]
    portion = (pixels-pixels.min(axis=0))/np.ptp(pixels,axis=0)
    head,hi = landmark(points,pixels,portion,(.10,.065),(.27,.28))
    tail,ti = landmark(points,pixels,portion,(.69,.79),(.90,.95))
    groups = np.repeat(np.argmax(np.asarray(masks),axis=0),4)
    return np.concatenate((head,tail)),np.r_[groups[hi],groups[ti]],len(head)


def trajectory(time):
    # Integrate a continuous heading and speed, leaving room to bank through
    # the bottom and crest of the route while still moving to screen left.
    begin,end = .09,.755
    dense = np.linspace(0,1,32*len(time)+1)
    pitch = PchipInterpolator([0,begin,.17,.222,.331,.375,.405,.495,.565,.64,.71,end,1],
                              [-49,-49,-63,-45,51,76,72,-20,-74,-74,-39,-11,-11])(dense)
    speed = smooth_keys(dense,[0,begin,.15,.215,.27,.325,.36,.415,.477,.52,.57,.635,.70,end,1],
                        [0,0,1.7,1.4,.9,3.,3.6,3.1,1.2,1.25,3.,3.4,1.35,0,0])
    radians = np.deg2rad(pitch)
    velocity = speed[:,None]*np.column_stack((-np.cos(radians),np.sin(radians)))
    trace = cumulative_trapezoid(velocity,dense,axis=0,initial=0)
    path = np.column_stack([np.interp(time,dense,axis) for axis in trace.T])
    # This return runs after the edit and restores the original pose for reuse.
    reset = smooth_keys(time,[0.,.825,.955,1.],[0.,0.,1.,1.])
    path *= (1-reset[:,None])
    return path,begin,end


def planar_basis(beam):
    right = np.cross(beam,[0.,0.,1.])
    right /= np.linalg.norm(right)
    return np.stack((right,np.cross(right,beam)))


def unit_rows(values):
    return values / np.maximum(np.linalg.norm(values,axis=1,keepdims=True),1e-12)


def anchor_frames(scene, mesh, masks, turns, stroke):
    anchor,group,head_count = anchored_points(scene,mesh,masks)
    frames = []
    for values in stroke:
        points = anchor.copy()
        for i,(axis,_,sign) in enumerate(turns):
            chosen = group==i
            points[chosen] = rotate(anchor[chosen],axis,sign*values[i]*np.pi/2)
        frames.append(np.stack((points[:head_count].mean(axis=0),points[head_count:].mean(axis=0))))
    return np.asarray(frames)


def follow(scene, mesh, masks, turns, stroke):
    frames = anchor_frames(scene,mesh,masks,turns,stroke)
    beam = -scene.light_vector
    basis = planar_basis(beam)
    time = np.linspace(0,1,len(frames))
    path,begin,end = trajectory(time)
    tangent = np.gradient(path,axis=0)
    direction = np.arctan2(tangent[:,1],tangent[:,0])
    local_axis = (frames[:,0]-frames[:,1])@basis.T
    body = np.arctan2(local_axis[:,1],local_axis[:,0])
    active = (time>=begin)&(time<=end)
    first,last = np.flatnonzero(active)[[0,-1]]
    bank = np.zeros(len(time))
    bank[active] = np.unwrap((body-direction)[active])
    bank[active] -= 2*np.pi*np.round(bank[first]/(2*np.pi))
    bank[:first] = smooth_keys(time[:first],[0.,time[first]],[0.,bank[first]])
    bank[last+1:] = smooth_keys(time[last+1:],[time[last],.825,.955,1.],[bank[last],bank[last],0.,0.])

    rigid = whole_curve(np.rad2deg(bank),np.zeros((len(time),3)),beam)
    center = frames.mean(axis=1)
    expected_center = center[0]+scene.n*(path@basis)
    for i,(mid, values) in enumerate(zip(center,rigid)):
        rotated,_,_ = rigid_frame(mid[None,:],None,None,values,scene.n)
        rigid[i,3:] = (expected_center[i]-rotated[0])/scene.n
    rigid[[0,-1]] = 0

    turned = np.asarray([rigid_frame(anchors,None,None,values,scene.n)[0]
                         for anchors,values in zip(frames,rigid)])
    measured = (turned[:,0]-turned[:,1])@basis.T
    error = np.rad2deg(np.arccos(np.clip((unit_rows(measured)*unit_rows(tangent)).sum(axis=1),-1.,1.)))
    if float(error[active].max())>.01:
        raise RuntimeError('The projected head axis does not follow the path')
    ray = -scene.light_vector
    wall = lambda points: points + ((scene.wall-points[:,1])/ray[1])[:,None]*ray
    landmarks_on_screen = scene.view_coordinates(wall(turned.reshape(-1,3)))[:,:2].reshape(-1,2,2)
    center_on_screen = scene.view_coordinates(wall(expected_center))[:,:2]
    screen_axis = landmarks_on_screen[:,0]-landmarks_on_screen[:,1]
    screen_direction = np.gradient(center_on_screen,axis=0)
    screen_cosines = (unit_rows(screen_axis)*unit_rows(screen_direction)).sum(axis=1)
    screen_error = np.rad2deg(np.arccos(np.clip(screen_cosines,-1.,1.)))
    if float(screen_error[active].max())>2.:
        raise RuntimeError('The visible head axis is misaligned after camera projection')
    audit = dict(frames_matching=np.flatnonzero(active).tolist(),max_angle_error_degrees=float(error[active].max()),
                 max_camera_angle_error_degrees=float(screen_error[active].max()),
                 head_tail_plane_vertices=(frames[0]@basis.T).tolist(),
                 screen_head_tail_px=landmarks_on_screen.tolist(),screen_path_px=center_on_screen.tolist(),
                 moving_axis=(unit_rows(measured)).tolist(),path_plane_widths=path.tolist())
    return rigid,audit


def run(model, camera, source, out):
    info,scene,tags,_,_=load_model(model,.055,(960,540),1,.62,'gallery',signed=True,tilt=TILT,
                                  protect_thin=True,framing=camera)
    framing = json.loads(camera.read_bytes())
    place(scene,keys(framing))
    plan = json.loads(source.read_bytes())
    pose = info['checkpoints'][-1]
    turns,stroke,_ = hold_gestures(plan,info['checkpoints'])[pose]
    mesh,normals=scene.faces,scene.normal
    for axis,slab,sign in info['moves'][:pose]:
        active=layer_mask(tags,scene.n,axis,slab)
        mesh,normals=transform(mesh,normals,active,axis,sign*np.pi/2)
        tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    masks=[layer_mask(tags,scene.n,axis,slab) for axis,slab,_ in turns]
    rigid,audit=follow(scene,mesh,masks,turns,stroke)
    vertices=gesture_geometry([boundary(mesh[mask]) for mask in masks],turns,stroke)
    margins=check_shot(scene,vertices,rigid)
    if min(margins.values()) <= 0:
        raise RuntimeError(f'The path does not fit the current stage: {margins}')
    audit['margins']=margins
    whale=next(item for item in plan['gestures'] if item['pose']==pose)
    whale['rigid']=rigid.tolist()

    samples=(np.arange(6)+1)/7
    angles=(samples*samples*(3-2*samples)).tolist()
    render=dict(plan,gestures=[whale],hold_frames=[int(i in (0,*info['checkpoints'])) for i in range(pose+1)],
                frame_budget=[6]*len(plan['turn_groups']),angles=[angles]*len(plan['turn_groups']))
    hold_gestures(render,info['checkpoints'])
    out.mkdir(parents=True,exist_ok=True)
    for name,data in (('motion-plan.json',plan),('render-plan.json',render),('heading-check.json',audit)):
        (out/name).write_text(json.dumps(data,indent=2),encoding='utf-8')
    print('Matched heading on',len(audit['frames_matching']),'moving frames. Margins:',margins,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','camera','source','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.model,args.camera,args.source,args.out)
