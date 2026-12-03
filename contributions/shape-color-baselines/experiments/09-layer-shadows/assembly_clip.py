"""Show the three physical depth parts, seating on one axle and turning independently."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from camera_search import bounds
from demo_spindle import tube
from render import FPS, Scene, edit_timing, load_model, movement_score, transform
from search import layer_mask, metrics


def eased(x):
    return x*x*(3-2*x)


def route_envelope(sculpt,shaft,slabs,moves):
    silhouettes = []
    faces,normals = sculpt.faces,sculpt.normal
    for axis,layer,sign in moves:
        for u in (0.,.25,.50,.75):
            projection,_ = transform(faces,normals,slabs[layer+1],axis,sign*u*np.pi/2)
            silhouettes.append(bounds(projection.reshape(-1,3)))
        faces,normals = transform(faces,normals,slabs[layer+1],axis,sign*np.pi/2)
    silhouettes.append(bounds(faces.reshape(-1,3)))
    return bounds(np.concatenate([*silhouettes,shaft.reshape(-1,3)]))


def view(stage,envelope,size,yaw,elevation):
    stage.camera_angles(yaw,elevation)
    image_plane = envelope.copy()
    if stage.wall_fold:
        x0,z0=stage.light_plane(envelope[:,0],envelope[:,2],envelope[:,1])
        depth=stage.folded_depth(x0,0.,stage.light_slope[0],1.)
        if not np.isfinite(depth).all() or (depth-envelope[:,1]<=0).any():
            raise ValueError('The folded receiver must lie behind every sculptural pose.')
        image_plane[:,[0,2]]=np.column_stack((x0,z0))+depth[:,None]*stage.light_slope
        image_plane[:,1]=depth
    elif stage.light_distance:
        shadow_x,shadow_z=stage.light_plane(*envelope[:,[0,2,1]].T)
        stretch=1.+stage.wall/stage.light_distance
        image_plane[:,[0,2]]=np.column_stack((shadow_x,shadow_z))*stretch+stage.wall*stage.light_slope
        image_plane[:,1]=stage.wall
    else:
        image_plane[:,[0,2]] += (stage.wall-envelope[:,1,None])*stage.light_slope
        image_plane[:,1] = stage.wall
    scene = np.concatenate((envelope,image_plane))
    two_dimensional = scene@np.stack((stage.right,stage.up),axis=1)
    lower = two_dimensional.min(axis=0)
    upper = two_dimensional.max(axis=0)
    stage.focal_x,stage.focal_z = .5*(lower+upper)
    wide,high = (upper-lower)/np.array([size[0]/size[1],1.])
    stage.ppu = stage.height/(max(wide/.85,high/.80))
    stage.prepare_canvas()


def clip(model,out,size,clearance,tilt,intro,clear_strength=0.,short_shaft=False,
         environment='indigo',timing='deliberate',turn_limit=None,fold=0.,
         lamp_distance=0.,lamp_radius=0.,corrected=False,wall_distance=2.10,smooth=.40):
    info,sculpt,tags,_,targets = load_model(model,clearance,size,2,smooth,'gallery',solid_slabs=True,
                                           protect_thin=True,soft_normals=True,tilt=tilt)
    n=sculpt.n
    body,normal,paint=sculpt.faces,sculpt.normal,sculpt.color
    if corrected:
        from currents_lamp import rescale
        body,normal=rescale(body,normal,lamp_distance*n)
    radius=1.24
    if short_shaft:
        from export_relief import inspect
        open_radius=inspect(body[:,:3,[0,2,1]])['axis_open_radius_mm']
        if open_radius<=radius:
            raise ValueError('The short shaft needs an uninterrupted central bore.')
        limits=(body[...,1].min()-.064*n,body[...,1].max()+.058*n)
    else:
        open_radius=None
        limits=(-.93*n,.94*n)
    shaft,shaft_normal = tube((0,limits[0],0),(0,limits[1],0),radius)
    glass=None
    if clear_strength:
        from clear_supports import mesh_parts, paint as transparent
        with np.load(model) as data:
            if not {'core_points','scaffold_points'}.issubset(data.files):
                raise ValueError('Use a joined slab archive containing opaque core and clear scaffold points.')
            core,web=data['core_points'],data['scaffold_points']
        opaque,c_n,c_c,c_t=mesh_parts(core,n,.40,clearance)
        scaffold,s_n,s_c,s_t=mesh_parts(web,n,.40,clearance)
        body,normal,paint,tags=(np.concatenate(pair) for pair in ((opaque,scaffold),(c_n,s_n),(c_c,s_c),(c_t,s_t)))
        core_count=len(opaque)
        glass=Scene(n,np.concatenate((scaffold,shaft)),np.concatenate((s_n,shaft_normal)),
                    np.r_[s_c,np.full(len(shaft),2)],size,2,'gallery',penumbra=.29,tilt=tilt)
    shutters = [layer_mask(tags,n,1,index) for index in (-1,0,1)]
    placement=info.get('phase_angles') if 'stage_start_quarters' not in info else None
    if placement:
        for moving,angle in zip(shutters,placement,strict=True):
            if angle:
                body,normal=transform(body,normal,moving,1,angle)
    slides = sum(zone[:,None,None]*np.array([[[0,index,0]]]) for index,zone in zip((-1,0,1),shutters))
    built = np.concatenate((body,shaft))
    normals = np.concatenate((normal,shaft_normal))
    colors=np.r_[paint,np.full(len(shaft),2)]
    opaque_count=core_count if glass else len(built)
    stage=Scene(n,built[:opaque_count],normals[:opaque_count],colors[:opaque_count],size,2,
                'gallery',penumbra=.29,tilt=tilt,point_distance=lamp_distance,
                source_radius=lamp_radius)
    stage.environment=environment
    stage.prepare_satin()
    depth_frames = [np.flatnonzero(zone) for zone in shutters]
    depth_ranges=[]
    initial_hulls=[]
    for faces in depth_frames:
        y=body[faces,:,1]
        depth_ranges.append((float(y.min()),float(y.max())))
        initial_hulls.append(bounds(body[faces].reshape(-1,3)))
    bare_clearance=min(b[0]-a[1] for a,b in zip(depth_ranges,depth_ranges[1:]))
    assert bare_clearance>0
    out.mkdir(parents=True,exist_ok=True)
    study=[]
    axle_cast=[]
    moves=info['moves'][:turn_limit]
    checkpoints=[state for state in info['checkpoints'] if state<=len(moves)]
    stage.wall=wall_distance*n
    if fold:
        stage.wall_fold=np.tan(np.deg2rad(fold))
        stage.wall_fold_center=stage.wall*stage.light_slope[0]
    sculpt.faces,sculpt.normal=body,normal
    all_poses = route_envelope(sculpt,shaft,shutters,moves)
    cast=None

    def capture(faces,normals,fixed=None):
        nonlocal cast
        if glass is None:
            return stage.render(faces,normals,fixed=fixed)
        image,cast,_=transparent(stage,glass,faces[:core_count],normals[:core_count],faces[core_count:],
                                 normals[core_count:],clear_strength)
        return image
    motion,holds,frames,events=edit_timing(checkpoints,len(moves),timing)
    temp_file=out/'one-axle.mp4'
    with TemporaryDirectory(dir=out) as scratch:
        scratch=Path(scratch)
        soundtrack=scratch/'score.wav'
        movement_score(soundtrack,frames,events,motion,holds,moves,'tidal')
        w,h=size
        cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(FPS),
             '-i','-','-i',str(soundtrack),'-af',f'adelay={intro*1000/FPS:.3f}:all=1','-c:a','aac',
             '-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(temp_file)]
        ff = subprocess.Popen(cmd,stdin=subprocess.PIPE)
        try:
            for i in range(intro):
                approach = eased(np.clip((i-7)/(intro-13),0,1))
                offset = (1-approach)*.27*n
                together=np.concatenate((body+slides*offset,shaft))
                extra = [part+[0,sign*offset,0] for part,sign in zip(initial_hulls,(-1,0,1))]
                focus = np.concatenate((all_poses,*extra)) if offset else all_poses
                view(stage,focus,size,-52+16*approach,10-3*approach)
                photo=capture(together,normals)
                if i in (0,intro//2,intro-1):
                    photo.save(out/f'assembly-{i}.png')
                ff.stdin.write(photo.tobytes())
            piece,local_normal=body,normal
            for j,hold in enumerate(holds):
                frames_now=np.concatenate((piece,shaft))
                facing=np.concatenate((local_normal,shaft_normal))
                still=capture(frames_now,facing)
                still.save(out/f'held-{j}.png')
                if short_shaft and glass is None:
                    tri=np.arange(len(piece)*2)
                    light=stage.light_coordinates(frames_now.reshape(-1,3))
                    depth,_=stage.raster_subset(light,tri,stage.light_size,stage.light_size)
                    alone=depth<stage.optical_depth_coord(stage.wall)
                    if np.any(alone&~stage.shadow):
                        raise RuntimeError('Adding a fixed opaque shaft removed an existing shadow')
                    axle_cast.append(dict(state=j,bare_samples=int(alone.sum()),
                                          additional_samples=int((stage.shadow&~alone).sum())))
                pixels=still.tobytes()
                for _ in range(hold):
                    ff.stdin.write(pixels)
                if j in checkpoints:
                    point=checkpoints.index(j)
                    physical=stage.wall_mask()
                    if stage.source_radius:
                        physical=stage.finite_shadow>=.50
                    loss=None
                    if cast is not None:
                        grid=np.arange(n)-n//2
                        x,z=stage.light_origin
                        row=np.rint((z+grid)*stage.light_step).astype(int)
                        col=np.rint((grid-x)*stage.light_step).astype(int)
                        density=cast[np.ix_(row,col)]
                        loss=int((~physical&(density<.90)).sum())
                        physical=physical|(density<.50)
                    study.append(dict(state=j,wall_iou=float(metrics(physical[None],targets[point][None])[0]),
                                      frac_projection_visible=stage.projection_in_camera(),
                                      object_occludes_wall=stage.occluded_wall_fraction if glass is None else None,
                                      clear_material_darkening_above_10_percent=loss))
                if j==len(moves):
                    break
                axis,layer,sign=moves[j]
                if axis!=1:
                    raise ValueError("A bearing requires turns around the common shaft.")
                rotating=shutters[layer+1]
                test=np.r_[rotating,np.zeros(len(shaft),dtype=bool)]
                fixed=stage.fixed_piece_buffers(frames_now,test) if glass is None else None
                for k in range(1,motion[j]+1):
                    av=eased(k/(motion[j]+1))
                    proposed,direction=transform(frames_now,facing,test,axis,sign*av*np.pi/2)
                    photo=capture(proposed,direction,fixed=fixed)
                    ff.stdin.write(photo.tobytes())
                piece,local_normal=transform(piece,local_normal,rotating,axis,sign*np.pi/2)
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError('Encoding the assembly animation failed.')
        finally:
            if ff.poll() is None:
                ff.stdin.close()
                ff.wait()
    audit=dict(frames=intro+frames,assembly_frames=intro,known_slab_depths=depth_ranges,
               minimum_gap_after_assembly=bare_clearance,light_fixed=True,fixture_radius_grid=radius,
               clear_scaffold_absorptivity=clear_strength,
               proof_poses=study)
    if short_shaft:
        audit.update(short_shaft=True,bore_radius_grid=open_radius,shaft_radius_clearance_grid=open_radius-radius,
                     axle_additional_shadow=axle_cast)
    if fold:
        audit.update(receiver_fold_degrees=fold,corner_x=stage.wall_fold_center)
    if lamp_distance:
        audit.update(lamp=dict(distance_grid=stage.light_distance,source_radius_grid=lamp_radius,
                               ray_samples=13 if lamp_radius else 1,wall_grid=stage.wall,
                               compensated_geometry=corrected))
    if placement:
        audit.update(initial_angles_degrees=np.rad2deg(placement).tolist())
    (out/'assembly.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--size',nargs=2,type=int,default=(1280,720))
    p.add_argument('--tilt',nargs=2,type=float,required=True)
    p.add_argument('--clearance',type=float,default=.18)
    p.add_argument('--intro',type=int,default=42)
    p.add_argument('--clear-scaffold',type=float,default=0.)
    p.add_argument('--short-shaft',action='store_true')
    p.add_argument('--environment',choices=('indigo','patina','plaster','bronze'),default='indigo')
    p.add_argument('--timing',choices=('tour','deliberate'),default='deliberate')
    p.add_argument('--turn-limit',type=int)
    p.add_argument('--fold-degrees',type=float,default=0.)
    p.add_argument('--lamp-distance',type=float,default=0.,help='Lamp distance in sculpture widths')
    p.add_argument('--lamp-radius',type=float,default=0.,help='Emitting radius in grid units')
    p.add_argument('--correct-lamp-perspective',action='store_true')
    p.add_argument('--wall-distance',type=float,default=2.10,help='Wall distance in sculpture widths')
    p.add_argument('--smooth',type=float,default=.40)
    a=p.parse_args()
    if a.intro<20:
        p.error('Give the assembly shot at least twenty frames.')
    if a.clear_scaffold<0:
        p.error('Scaffold absorptivity cannot be negative.')
    if a.turn_limit is not None and a.turn_limit<1:
        p.error('The assembly film needs at least one turn.')
    if abs(a.fold_degrees)>46:
        p.error('The folded receiver range is −46° through 46°.')
    if a.wall_distance<=1. or a.lamp_distance<0. or a.lamp_radius<0.:
        p.error('Set a wall distance above one width and non-negative lamp dimensions.')
    if a.smooth<0.:
        p.error('Surface smoothing cannot be negative.')
    if a.lamp_distance and (a.fold_degrees or a.clear_scaffold):
        p.error('The assembly lamp uses an opaque sculpture and a flat wall.')
    if (a.lamp_radius or a.correct_lamp_perspective) and not a.lamp_distance:
        p.error('Finite lamps and perspective compensation need a lamp distance.')
    clip(a.model,a.out,tuple(a.size),a.clearance,tuple(a.tilt),a.intro,a.clear_scaffold,
         a.short_shaft,a.environment,a.timing,a.turn_limit,a.fold_degrees,a.lamp_distance,
         a.lamp_radius,a.correct_lamp_perspective,a.wall_distance,a.smooth)
