"""Render Reef's wave-to-whale transition and the breach as a continuous shot."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from adaptive_motion import TILT
from cinematic_take import ease, hold_gestures, keys, place, rigid_frame
from reef_combined_motion import whole_curve
from reef_whale_heading import anchor_frames, planar_basis, unit_rows
from render import FPS, load_model, transform
from search import layer_mask, rotate


def on_wall(scene, points, beam):
    return points + ((scene.wall-points[:,1])/beam[1])[:,None]*beam


def wall_pixels(scene, pixels):
    screen = np.column_stack((
        scene.focal_x+(pixels[:,0]+.5-scene.width/2)/scene.ppu,
        scene.focal_z-(pixels[:,1]+.5-scene.height/2)/scene.ppu,
        np.zeros(len(pixels)),
    ))
    eye = np.array([scene.focal_x,scene.focal_z,-scene.lens_distance]) @ scene.basis.T
    rays = screen @ scene.basis.T-eye
    return eye+((scene.wall-eye[1])/rays[:,1])[:,None]*rays


def shift_for_target(scene, center, target, basis):
    return (((target-center)@basis.T)@basis)/scene.n


def turning(mesh,normals,parts,turns,values):
    for part,(axis,_,sign),value in zip(parts,turns,values):
        mesh,normals=transform(mesh,normals,part,axis,sign*value*np.pi/2)
    return mesh,normals


def breach(scene, mesh, parts, turns, stroke, beam, basis):
    flight,kick = 34,7
    u = np.linspace(0,1,flight+1)
    t = np.arange(kick+1)[1:] / kick
    x = 765.-222.*u
    apex = .51
    y = 184.+np.where(u<=apex,128.*((u-apex)/apex)**2,130.*((u-apex)/(1-apex))**2)
    coast = 1.-(1.-t)**3
    desired = np.c_[np.r_[x,543.-11.*coast],np.r_[y,314.+8.*coast]]
    target = wall_pixels(scene,desired)
    progress = np.r_[u*.88,.88+.12*t]
    source = np.linspace(0,1,len(stroke))
    detail = np.column_stack([np.interp(progress,source,column) for column in stroke.T])
    anchors = anchor_frames(scene,mesh,parts,turns,detail)
    local = (anchors[:,0]-anchors[:,1])@basis.T
    tangent = np.gradient(target@basis.T,axis=0)
    bank = np.unwrap(np.arctan2(local[:,1],local[:,0])-np.arctan2(tangent[:,1],tangent[:,0]))
    bank -= 2*np.pi*np.round(bank[0]/(2*np.pi))
    rigid = whole_curve(np.rad2deg(bank),np.zeros((len(bank),3)),beam)
    depth = np.r_[.04+np.where(u<=apex,.42*((u-apex)/apex)**2,
                               .33*((u-apex)/(1-apex))**2),.37+.015*coast]
    measured = []
    for pair,wall,values,along_light in zip(anchors,target,rigid,depth):
        turned,_,_ = rigid_frame(pair,None,None,values,scene.n)
        values[3:] = shift_for_target(scene,turned.mean(axis=0),wall,basis)+along_light*beam
        measured.append((turned[0]-turned[1])@basis.T)
    alignment = (unit_rows(np.asarray(measured))*unit_rows(tangent)).sum(axis=1)
    if not np.allclose(alignment,1.,atol=1e-7):
        raise RuntimeError('The whale does not face its trajectory')
    return detail,rigid,bank,desired,anchors


def run(model, camera, source, out):
    info,scene,tags,_,_=load_model(model,.055,(960,540),1,.62,'gallery',signed=True,
                                   penumbra=.29,tilt=TILT,protect_thin=True,soft_normals=True,
                                   framing=camera,cavity_strength=.48)
    plan=json.loads(source.read_bytes())
    scene.environment='patina'
    scene.prepare_satin()
    scene.key_window=plan.get('fixed_light_window')
    place(scene,keys(json.loads(camera.read_bytes())))
    wave,whale=info['checkpoints'][-2:]
    mesh,normal=scene.faces,scene.normal
    for axis,layer,sign in info['moves'][:wave]:
        active=layer_mask(tags,scene.n,axis,layer)
        mesh,normal=transform(mesh,normal,active,axis,sign*np.pi/2)
        tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    change=info['moves'][wave:whale]
    parts=[layer_mask(tags,scene.n,axis,layer) for axis,layer,_ in change]
    fractions=np.array(plan['angles'][-1])
    if fractions.ndim==1:
        fractions=np.repeat(fractions[:,None],len(change),axis=1)
    fractions[-1]=1.
    whale_mesh,whale_normal=turning(mesh,normal,parts,change,fractions[-1])
    new_tags=tags.copy()
    for active,(axis,_,sign) in zip(parts,change):
        new_tags[active]=np.rint(rotate(tags[active],axis,sign*np.pi/2)).astype(tags.dtype)
    layers,stroke,_=hold_gestures(plan,info['checkpoints'])[whale]
    whale_parts=[layer_mask(new_tags,scene.n,axis,layer) for axis,layer,_ in layers]
    beam=-scene.light_vector
    basis=planar_basis(beam)
    detail,rigid,bank,path,anchors=breach(scene,whale_mesh,whale_parts,layers,stroke,beam,basis)
    projected=mesh.reshape(-1,3)@basis.T
    wave_mid=(projected.min(axis=0)+projected.max(axis=0))/2@basis
    start=scene.view_coordinates(on_wall(scene,wave_mid[None,:],beam))[0,:2]
    seconds=np.linspace(0,1,len(fractions))
    travel=ease(seconds)
    transition_pixels=start+(path[0]-start)*travel[:,None]
    transition_world=wall_pixels(scene,transition_pixels)
    roll = bank[0]*ease(np.clip((seconds-.63)/.37,0,1))
    transform_curve=whole_curve(np.rad2deg(roll),np.zeros((len(roll),3)),beam)

    out.mkdir(parents=True,exist_ok=True)
    video=out/'continuous-shot.mp4'
    encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
                              '-video_size',f'{scene.width}x{scene.height}','-framerate',str(FPS),'-i','-',
                              '-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],
                             stdin=subprocess.PIPE)
    frames=[]
    def draw(body,direction,stage,pixel):
        image=scene.render(body,direction)
        index=len(frames)
        xy=scene.view_coordinates(body.reshape(-1,3))[:,:2]
        margin=np.minimum(xy.min(axis=0),np.array((scene.width,scene.height))-xy.max(axis=0)).min()
        frames.append(dict(index=index,stage=stage,shadow_center_px=pixel.tolist(),
                           body_margin=float(margin),shadow_coverage=scene.projection_in_camera(),
                           overlap=scene.occluded_wall_fraction))
        if index in (0,len(fractions)-1,len(fractions)+16,len(fractions)+33,len(fractions)+40):
            image.save(out/f'beat-{index}.png')
        encoder.stdin.write(image.tobytes())

    try:
        for index,(turns,values,wall) in enumerate(zip(fractions,transform_curve,transition_world)):
            body,direction=turning(mesh,normal,parts,change,turns)
            body,direction,_=rigid_frame(body,direction,None,values,scene.n)
            footprint=body.reshape(-1,3)@basis.T
            center=(footprint.min(axis=0)+footprint.max(axis=0))/2@basis
            merge=ease(np.clip((seconds[index]-.70)/.30,0,1))
            first_anchors,_,_=rigid_frame(anchors[0],None,None,values,scene.n)
            center=(1-merge)*center+merge*first_anchors.mean(axis=0)
            depth=(rigid[0,3:]@beam)*travel[index]
            body+=scene.n*(shift_for_target(scene,center,wall,basis)+depth*beam)
            draw(body,direction,'transition',transition_pixels[index])
        for index in range(1,len(detail)):
            body,direction=turning(whale_mesh,whale_normal,whale_parts,layers,detail[index])
            body,direction,_=rigid_frame(body,direction,None,rigid[index],scene.n)
            draw(body,direction,'breach',path[index])
    finally:
        encoder.stdin.close()
        status=encoder.wait()
    if status:
        raise RuntimeError('The shot encoder failed')
    report=dict(fps=FPS,transition_frames=len(fractions),breach_frames=len(detail)-1,frames=frames,
                viewpoint=json.loads(camera.read_bytes()),
                minimum_body_margin=min(row['body_margin'] for row in frames),
                minimum_shadow_coverage=min(row['shadow_coverage'] for row in frames),
                maximum_overlap=max(row['overlap'] for row in frames))
    (out/'shot.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print({key:value for key,value in report.items() if key not in ('frames','viewpoint')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('model','camera','plan','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    run(args.model,args.camera,args.plan,args.out)
