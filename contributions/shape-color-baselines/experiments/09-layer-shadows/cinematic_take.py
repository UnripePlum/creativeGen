"""Film a single continuous sculpture sequence while keeping its beam and wall fixed."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from render import FPS,load_model,movement_score,transform
from reef_carrier import cells
from search import layer_mask,metrics,rotate


def ease(x):
    return x*x*(3-2*x)


def keys(camera):
    return np.array([camera['azimuth'],camera['elevation'],camera['center_x_widths'],
                     camera['center_z_widths'],camera['view_height_widths'],camera.get('lens_distance_widths',0.)])


def place(scene,values):
    yaw,pitch,x,z,span,lens=values
    scene.camera_angles(yaw,pitch)
    scene.focal_x=x*scene.n
    scene.focal_z=z*scene.n
    scene.ppu=scene.height/(span*scene.n)
    scene.lens_distance=lens*scene.n
    scene.prepare_canvas()


def frame_plan(moves, checkpoints, path, moving, holds, intro):
    plan = json.loads(path.read_bytes()) if path is not None else {}
    sizes = plan.get('turn_groups',[1]*len(moves))
    if not sizes or sum(sizes)!=len(moves) or min(sizes)<1:
        raise ValueError('Turn groups must partition the recorded turns')
    boundaries = np.r_[0,np.cumsum(sizes)].tolist()
    groups = [moves[a:b] for a,b in zip(boundaries,boundaries[1:])]
    for group in groups:
        if len({axis for axis,_,_ in group})!=1 or len({layer for _,layer,_ in group})!=len(group):
            raise ValueError('Parallel turns require distinct layers on the same axis')
    default_frames = sum(moving)
    moving = plan.get('frame_budget',moving)
    holds = plan.get('hold_frames',holds)
    intro = plan.get('arrival_frames',intro)
    if len(moving)!=len(groups) or min(moving)<6:
        raise ValueError('Each turn group needs at least six frames')
    if not {'hold_frames','arrival_frames','turn_groups'}.intersection(plan) and sum(moving)!=default_frames:
        raise ValueError('A timing-only plan must keep the original motion duration')
    if len(holds)!=len(moves)+1 or min(holds)<0:
        raise ValueError('A nonnegative hold is needed for each pose')
    if any(pose not in boundaries or holds[pose]<1 for pose in checkpoints):
        raise ValueError('A checkpoint needs a hold at the boundary between groups')
    if any(wait and pose not in boundaries for pose,wait in enumerate(holds)):
        raise ValueError('A parallel group cannot pause between its component turns')
    if intro!=0 and intro<11:
        raise ValueError('Arrival must be skipped or have at least eleven frames')
    default = [[ease((i+1)/(count+1)) for i in range(count)] for count in moving]
    samples = plan.get('angles',default)
    if len(samples)!=len(groups):
        raise ValueError('Each group needs a rotation curve')
    curves=[]
    for row,count,size in zip(samples,moving,sizes):
        fractions=np.asarray(row)
        if fractions.ndim==1:
            fractions=np.repeat(fractions[:,None],size,axis=1)
        if fractions.shape!=(count,size) or not np.isfinite(fractions).all():
            raise ValueError('Each rotation needs a finite angle for every frame')
        advances = np.diff(np.vstack((np.zeros(size),fractions,np.ones(size))),axis=0)
        if np.any(advances<0) or (size==1 and np.any(advances==0)):
            raise ValueError('Each rotation must progress monotonically through a quarter turn')
        curves.append(fractions)
    return groups,boundaries,moving,holds,intro,curves,plan.get('static_camera',False)


def hold_gestures(plan,checkpoints):
    gestures={}
    for item in plan.get('gestures',[]):
        pose = item['pose']
        turns = item.get('turns',[])
        if pose not in checkpoints or pose in gestures:
            raise ValueError('Gestures need distinct story checkpoints')
        if len({axis for axis,_,_ in turns})>1 or len({layer for _,layer,_ in turns})!=len(turns):
            raise ValueError('A gesture needs distinct layers on one axis')
        rigid = np.asarray(item['rigid'],dtype=float) if 'rigid' in item else None
        if rigid is not None and (rigid.ndim!=2 or rigid.shape[1]!=6 or len(rigid)<2
                                  or not np.isfinite(rigid).all() or np.any(rigid[[0,-1]]!=0)):
            raise ValueError('A rigid gesture needs six finite values per frame and neutral endpoints')
        if not turns and rigid is None:
            raise ValueError('A gesture needs a layer turn or a rigid movement')
        stroke = (np.asarray(item['fractions'],dtype=float) if 'fractions' in item
                  else np.zeros((len(rigid) if rigid is not None else 0,0)))
        if (stroke.ndim!=2 or stroke.shape[1]!=len(turns) or len(stroke)<2
                or not np.isfinite(stroke).all() or np.any(abs(stroke)>1) or np.any(stroke[-1]!=0)
                or (rigid is not None and len(stroke)!=len(rigid))):
            raise ValueError('A gesture must complete finite movements and return to its checkpoint')
        gestures[pose] = turns,stroke,rigid
    return gestures


def rigid_frame(body,normals,carrier,values,width):
    if not np.any(values):
        return body,normals,carrier
    rotation = Rotation.from_euler('xyz',values[:3],degrees=True).as_matrix().T
    offset = width*values[3:]
    cover = carrier@rotation+offset if carrier is not None else None
    direction = normals@rotation if normals is not None else None
    return body@rotation+offset,direction,cover


def film(model,framing,out,dimensions,material,smooth,cavity,clearance,motion_plan=None,supersample=2):
    info,scene,tags,_,goal=load_model(model,clearance,dimensions,supersample,smooth,'gallery',signed=True,
                                     penumbra=.29,tilt=(.65,.55),protect_thin=True,soft_normals=True,
                                     framing=framing,cavity_strength=cavity)
    checkpoints=info['checkpoints']
    turns=len(info['moves'])
    if len(checkpoints)!=3 or not 0<=checkpoints[0]<checkpoints[1]<checkpoints[2] or checkpoints[-1]!=turns:
        raise ValueError('The camera needs three ordered story poses ending at the last turn.')
    _,wave_pose,last_pose=checkpoints
    scene.environment=material
    scene.prepare_satin()
    camera=keys(json.loads(framing.read_bytes()))
    entering=camera+np.array([25.5,2.6,-.192,.035,.24,0.])
    wave=camera+np.array([-4.9,2.8,.057,.019,.042,0.])
    whale=camera+np.array([-7.8,-.65,.066,.017,.072,0.])
    intro=37
    if checkpoints==[0,3,7]:
        moving=[24,11,11,12,11,12,13]
        holds=[27,2,2,43,1,2,1,64]
    else:
        moving=[13]*turns
        moving[0]=22
        holds=[2]*(turns+1)
        holds[0],holds[wave_pose],holds[last_pose]=27,43,64
    groups,poses,moving,holds,intro,angles,static_camera = frame_plan(
        info['moves'],checkpoints,motion_plan,moving,holds,intro)
    custom=json.loads(motion_plan.read_bytes()) if motion_plan is not None else {}
    opening_rigid=np.asarray(custom.get('opening_rigid',np.zeros(6)),dtype=float)
    if opening_rigid.shape!=(6,) or not np.isfinite(opening_rigid).all():
        raise ValueError('Opening pose needs six finite rigid-motion values')
    scene.key_window=custom.get('fixed_light_window')
    scene.key_disk=custom.get('fixed_light_disk')
    scene.muted_body=custom.get('muted_body',False)
    gestures=hold_gestures(custom,checkpoints)
    cell_surface,cell_tags = cells(scene.n,clearance) if custom.get('clear_carrier',False) else (None,None)
    if static_camera:
        wave=whale=camera
    out.mkdir(parents=True,exist_ok=True)
    total=intro+sum(moving)+sum(holds)+sum(len(stroke) for _,stroke,_ in gestures.values())
    marks,position=[],intro
    audio_holds=[holds[i]+(len(gestures[i][1]) if i in gestures else 0) for i in poses]
    for step,motion,wait in zip(poses[1:],moving,audio_holds):
        position += motion+wait
        marks.append((position,{wave_pose:392,last_pose:523.25}.get(step,0)))
    audio_holds[0]+=intro
    timeline=[]
    opaque=hashlib.sha256()
    media=out/'REEF_AND_TIDES.mp4'
    with TemporaryDirectory(dir=out) as work:
        score=Path(work)/'score.wav'
        movement_score(score,total,marks,moving,audio_holds,[group[0] for group in groups],'tidal')
        w,h=dimensions
        encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
                                  '-video_size',f'{w}x{h}','-framerate',str(FPS),'-i','-','-i',str(score),
                                  '-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k',
                                  '-movflags','+faststart',str(media)],stdin=subprocess.PIPE)
        planned=0
        used=None
        cached=None

        def draw(body,normals,location,tick,role,fixed=None,repeat=False,angle_fraction=None,carrier=None):
            nonlocal used,cached,planned
            switched=used is None or not np.array_equal(used,location)
            if switched:
                place(scene,location)
                used=location.copy()
            if switched or not repeat or cached is None:
                cached=scene.render(body,normals,fixed=fixed if not switched else None,carrier=carrier)
            image=cached
            planned+=1
            replay=scene.wall_mask()
            opaque.update(replay.tobytes())
            coverage=scene.projection_in_camera()
            view=dict(index=planned-1,at_move=tick,kind=role,camera=location.tolist(),
                      projection_coverage=coverage,occluded_fraction=scene.occluded_wall_fraction,
                      mask_sha256=hashlib.sha256(replay.tobytes()).hexdigest())
            if angle_fraction is not None:
                view['angle_fraction']=angle_fraction
            if carrier is not None:
                corners=scene.view_coordinates(carrier.reshape(-1,3))[:,:2]
                margin=np.minimum(corners.min(axis=0),np.array((scene.width,scene.height))-corners.max(axis=0))
                view['carrier_margin_px']=float(margin.min()/supersample)
            timeline.append(view)
            encoder.stdin.write(image.tobytes())
            return image,view,replay

        def rotate_frame(body,direction,selected,group,values,cover,cover_selected):
            for index,((axis,_,sign),subset,value) in enumerate(zip(group,selected,values)):
                angle=sign*value*np.pi/2
                body,direction=transform(body,direction,subset,axis,angle)
                if cover is not None:
                    cover=cover.copy()
                    tile=cover_selected[index]
                    cover[tile]=rotate(cover[tile].reshape(-1,3),axis,angle).reshape(-1,4,3)
            return body,direction,cover

        checks=[]
        try:
            mesh,normal=scene.faces,scene.normal
            first_body,first_normal,first_cover=rigid_frame(mesh,normal,cell_surface,opening_rigid,scene.n)
            previous=None
            for i in range(intro):
                phase=ease(np.clip((i-4)/(intro-10),0,1))
                image,row,wall=draw(first_body,first_normal,(1-phase)*entering+phase*camera,0,'arrival',
                                    repeat=previous==phase,carrier=first_cover)
                if i in (0,intro//2,intro-1):
                    image.save(out/f'arrival-{i}.png')
                previous=phase
            for group_index,j in enumerate(poses):
                wait=holds[j]
                held,held_normal,held_cover=(first_body,first_normal,first_cover) if j==0 else (mesh,normal,cell_surface)
                for i in range(wait):
                    step=i/max(1,wait-1)
                    direction=1-abs(2*step-1)
                    pose = camera
                    if j==wave_pose and not static_camera:
                        pose=(1-ease(direction))*camera+ease(direction)*wave
                    if j==last_pose and not static_camera:
                        amount=ease(np.clip((i-4)/max(1,wait-18),0,1))
                        pose=(1-amount)*camera+amount*whale
                    image,record,actual=draw(held,held_normal,pose,j,'hold',repeat=i>0,carrier=held_cover)
                    if j in checkpoints and i in (0,wait//2,wait-1):
                        destination=f'hold-{j}-{i}.png'
                        image.save(out/destination)
                        index=checkpoints.index(j)
                        checks.append(dict(pose=j,frame=record['index'],wall_iou=float(metrics(actual[None],goal[index,None])[0]),
                                           image=destination,wall_sha256=record['mask_sha256']))
                    if i==wait//3 and j in gestures:
                        gesture,stroke,rigid=gestures[j]
                        selected=[layer_mask(tags,scene.n,axis,layer) for axis,layer,_ in gesture]
                        shells=[layer_mask(cell_tags,scene.n,axis,layer) for axis,layer,_ in gesture] if cell_tags is not None else []
                        if not all(part.any() for part in selected):
                            raise ValueError('A gesture cannot select an empty layer')
                        fixed=scene.fixed_piece_buffers(mesh,np.logical_or.reduce(selected)) if rigid is None else None
                        expected=record['mask_sha256']
                        peak_motion = stroke if rigid is None else rigid[:,3:]
                        peak=int(np.argmax(np.linalg.norm(peak_motion,axis=1)))
                        for phase,values in enumerate(stroke):
                            body,direction,cover=rotate_frame(mesh,normal,selected,gesture,values,cell_surface,shells)
                            if rigid is not None:
                                body,direction,cover=rigid_frame(body,direction,cover,rigid[phase],scene.n)
                            view,row,_=draw(body,direction,pose,j,'gesture',fixed,
                                           angle_fraction=values.tolist(),carrier=cover)
                            if rigid is not None:
                                row['rigid_degrees']=rigid[phase,:3].tolist()
                                row['offset_widths']=rigid[phase,3:].tolist()
                            if phase==peak:
                                view.save(out/f'gesture-{j}.png')
                        if row['mask_sha256']!=expected:
                            raise RuntimeError('The gesture did not return to its initial shadow')
                if j==turns:
                    break
                group=groups[group_index]
                selected=[layer_mask(tags,scene.n,axis,layer) for axis,layer,_ in group]
                shells=[layer_mask(cell_tags,scene.n,axis,layer) for axis,layer,_ in group] if cell_tags is not None else []
                active=np.logical_or.reduce(selected)
                place(scene,camera)
                used=camera.copy()
                settles=j==0 and np.any(opening_rigid)
                fixed=None if settles else scene.fixed_piece_buffers(mesh,active)
                steps=angles[group_index]
                for i,values in enumerate(steps):
                    transit,direction,cover=rotate_frame(mesh,normal,selected,group,values,cell_surface,shells)
                    if settles:
                        amount=1-ease((i+1)/len(steps))
                        transit,direction,cover=rigid_frame(transit,direction,cover,amount*opening_rigid,scene.n)
                    fraction=float(values[0]) if len(values)==1 else values.tolist()
                    draw(transit,direction,camera,j,'motion',fixed,angle_fraction=fraction,carrier=cover)
                for (axis,_,sign),subset in zip(group,selected):
                    mesh,normal=transform(mesh,normal,subset,axis,sign*np.pi/2)
                    tags[subset]=np.rint(rotate(tags[subset],axis,sign*np.pi/2)).astype(tags.dtype)
                for (axis,_,sign),subset in zip(group,shells):
                    cell_surface[subset]=rotate(cell_surface[subset].reshape(-1,3),axis,sign*np.pi/2).reshape(-1,4,3)
                    cell_tags[subset]=np.rint(rotate(cell_tags[subset],axis,sign*np.pi/2))
                print('Rendered turn group',group_index+1,flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('The film encoding failed.')
        finally:
            if encoder.poll() is None:
                encoder.stdin.close()
                encoder.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(media),'-f','null','-'],check=True)
    if planned!=total:
        raise RuntimeError('Wrong number of rendered frames')
    for pose in checkpoints:
        observed={row['wall_sha256'] for row in checks if row['pose']==pose}
        if len(observed)!=1:
            raise RuntimeError('Camera movement modified a fixed physical projection')
    report=dict(total_frames=planned,duration=planned/FPS,dimensions=dimensions,material=material,supersample=supersample,
                geometry_uses_clearance=clearance,surface_smooth=smooth,asset=model.name,turn_groups=groups,
                clear_carrier=cell_surface is not None,gestures=list(gestures),fixed_light_window=scene.key_window,
                light_fixed=True,wall_widths=scene.wall/scene.n,synthetic_sound_events=marks,
                mask_sequence_sha256=opaque.hexdigest(),checks=checks,
                arrival_visibility=[round(1-row['occluded_fraction'],5) for row in timeline if row['kind']=='arrival'],
                min_wall_coverage_after_arrival=min(row['projection_coverage'] for row in timeline[intro:]),
                max_object_wall_overlap_after_arrival=max(row['occluded_fraction'] for row in timeline[intro:]),frames=timeline)
    if cell_surface is not None:
        report['minimum_cube_margin_px']=min(row['carrier_margin_px'] for row in timeline)
    (out/'cinematic.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print({k:v for k,v in report.items() if k not in ('frames','arrival_visibility')},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('framing',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',nargs=2,type=int,default=(1440,810))
    parser.add_argument('--material',choices=('patina','indigo','limestone'),default='patina')
    parser.add_argument('--smooth',type=float,default=.62)
    parser.add_argument('--cavity',type=float,default=.48)
    parser.add_argument('--clearance',type=float,default=.095)
    parser.add_argument('--motion-plan',type=Path)
    parser.add_argument('--supersample',choices=(1,2),type=int,default=2)
    a=parser.parse_args()
    film(a.model,a.framing,a.out,tuple(a.size),a.material,a.smooth,a.cavity,a.clearance,a.motion_plan,a.supersample)
