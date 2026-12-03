"""Compare a front support aligned with the incident beam against an axial extension."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from current_study import STATES,TILT
from currents_lamp import rescale
from demo_spindle import tube
from render import Scene,e04,load_model,transform
from search import layer_mask,metrics,rotate


def cast(scene,faces):
    positions=scene.light_coordinates(faces.reshape(-1,3))
    depth,_=e04.rasterize(positions,mesh_triangles(faces),scene.light_size,scene.light_size)
    return depth<scene.optical_depth_coord(scene.wall)


def mesh_triangles(faces):
    return np.arange(len(faces)*4,dtype=np.int32).reshape(-1,4)[:,[0,1,2,0,2,3]].reshape(-1,3)


def setups(source,slabs,world):
    observations=[]
    for code in (-1,0,1):
        choose=layer_mask(slabs,world.n,1,code)
        part=source[choose].reshape(-1,3)
        records=[]
        for clock in range(4):
            turned=rotate(part,1,clock*np.pi/2).reshape(-1,4,3)
            records.append(cast(world,turned))
        observations.append(records)
    return [np.logical_or.reduce([p[clock] for p,clock in zip(observations,angles)]) for angles in STATES]


def choose_pin(world,maps,shaft,attachment):
    wall=np.stack(maps)
    support=np.packbits(wall.reshape(len(wall),-1),axis=1)
    mass=wall.sum((1,2))
    counts=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    all_pins=[]
    n=world.n
    xx,zz=world.light_plane(*attachment[[0,2,1]])
    for length,radius,steer in product((.43,.73,1.03),(.94,1.10,1.24),(-.26,0.,.26,.53,.81,1.0,1.22,)):
        y=attachment[1]-length*n
        position=np.asarray([xx,zz])*(1.+y/world.light_distance)+y*world.light_slope
        x,z=steer*position
        bar,direction=tube((x,y,z),attachment,radius)
        joint=cast(world,np.concatenate((shaft,bar)))
        remainder=(np.packbits(joint.ravel())[None]&~support)
        spill=counts[remainder].sum(1)
        score=float(spill.max()/mass.min())
        all_pins.append((score,dict(beam_fraction=steer,length_widths=length,radius_grid=radius,
                                    end_grid=[x,y,z],max_added_central_samples=int(spill.max()),
                                    mean_added_central_samples=float(spill.mean()),
                                    affected_poses=int((spill>0).sum())),(bar,direction)))
    return sorted(all_pins,key=lambda item:item[0])


def pupil_support(world,body,slots,shaft,extension):
    """Accumulate the extra opacity from the rod with 13 area-light samples."""
    n=world.n
    parts=[]
    for layer in (-1,0,1):
        movable=body[layer_mask(slots,n,1,layer)]
        triangles=mesh_triangles(movable)
        parts.append([(rotate(movable.reshape(-1,3),1,t*np.pi/2),triangles) for t in range(4)])
    # Output coordinates match the fine shadow plane. Only the rod footprint can gain opacity.
    center=world.light_coordinates(extension.reshape(-1,3))
    low=np.floor(center[:,:2].min(0)-world.source_radius*world.light_step*2-4).astype(int)
    high=np.ceil(center[:,:2].max(0)+world.source_radius*world.light_step*2+4).astype(int)
    domain_x,domain_y=high-low+1
    blockage=np.zeros((len(STATES),domain_y,domain_x),dtype=np.uint8)
    cutoff=world.optical_depth_coord(world.wall)
    plane_perspective=world.wall/(world.light_distance+world.wall)
    raw_pupil=np.arange(13)
    theta=raw_pupil*(np.pi*(3-np.sqrt(5)))
    r=np.sqrt((raw_pupil+.5)/13)*world.source_radius*world.light_step
    shaft_buffer=(shaft.reshape(-1,3),mesh_triangles(shaft))
    attachment=(extension.reshape(-1,3),mesh_triangles(extension))

    def raster(blocker, dx, dz):
        v,indices=blocker
        coords=world.light_coordinates(v)
        scale=v[:,1]/(world.light_distance+v[:,1])
        dx_round,dz_round=np.rint(np.array([dx,-dz])*plane_perspective)
        coords[:,0]+=dx*scale-low[0]-dx_round
        coords[:,1]-=dz*scale+low[1]+dz_round
        mask,_=e04.rasterize(coords,indices,domain_x,domain_y)
        return mask<cutoff

    for dx,dz in zip(r*np.cos(theta),r*np.sin(theta)):
        stop=raster(attachment,dx,dz)&~raster(shaft_buffer,dx,dz)
        if not stop.any():
            continue
        sheet=[np.stack([raster(plate,dx,dz) for plate in layer]) for layer in parts]
        only=stop[None]&~(sheet[0][STATES[:,0]]|sheet[1][STATES[:,1]]|sheet[2][STATES[:,2]])
        blockage+=only
    noticeable=(blockage>=2).sum((1,2))
    strong=(blockage>=7).sum((1,2))
    return dict(maximum_darkening=float(blockage.max()/13),poses_with_over_10_percent=int((noticeable>0).sum()),
                max_samples_with_over_10_percent=int(noticeable.max()),
                max_samples_with_over_50_percent=int(strong.max()))


def stage(base, geometry, normals, colors, settings):
    shot=Scene(base.n,geometry,normals,colors,(720,405),1,'gallery',penumbra=.25,
               tilt=TILT,point_distance=3.25,source_radius=.82)
    shot.environment='plaster'
    shot.camera_angles(settings['azimuth'],settings['elevation'])
    shot.wall=settings['wall_widths']*shot.n
    shot.focal_x=(settings['center_x_widths']-.08)*shot.n
    shot.focal_z=settings['center_z_widths']*shot.n
    shot.ppu=shot.height/((settings['view_height_widths']+.37)*shot.n)
    shot.lens_distance=settings['lens_distance_widths']*shot.n
    shot.prepare_satin()
    shot.prepare_canvas()
    return shot


def run(model,framing,out):
    camera=json.loads(framing.read_bytes())
    info,base,slots,_,_=load_model(model,.082,(720,405),1,.62,'gallery',solid_slabs=True,
                                  tilt=TILT,protect_thin=True,soft_normals=True,framing=framing)
    faces,normals=rescale(base.faces,base.normal,3.25*base.n)
    attachment=np.array([0.,faces[...,1].min()-.047*base.n,0.])
    axis_tip=np.array([0.,faces[...,1].max()+.058*base.n,0.])
    shaft,shaft_dir=tube(attachment,axis_tip,1.24)
    optical=stage(base,faces,normals,base.color,camera)
    masks=setups(faces,slots,optical)
    choices=choose_pin(optical,masks,shaft,attachment)
    target=[item for item in choices if item[1]['length_widths']==.73 and item[1]['radius_grid']>=1.1]
    tilted=target[0]
    plain=next(item for item in target if item[1]['radius_grid']==tilted[1]['radius_grid'] and item[1]['beam_fraction']==0.)
    rows=[('Short axle',dict(),None),('Coaxial extension',plain[1],plain[2]),
          ('Extension aimed across the beam',tilted[1],tilted[2])]
    conditions=[info['rear_fan']['rear_before'],info['rear_fan']['rear_after'],[1,0,3],[2,3,2]]
    panel=Image.new('RGB',(1512,682),'#15242a')
    names=ImageDraw.Draw(panel)
    out.mkdir(parents=True,exist_ok=True)
    proof=[]
    exact=[]
    for row,(label,parameters,extension) in enumerate(rows):
        vertices=np.concatenate((faces,shaft)) if extension is None else np.concatenate((faces,shaft,extension[0]))
        directions=np.concatenate((normals,shaft_dir)) if extension is None else np.concatenate((normals,shaft_dir,extension[1]))
        colors=np.r_[base.color,np.full(len(vertices)-len(faces),2)]
        room=stage(base,vertices,directions,colors,camera)
        tag=np.concatenate((slots,np.full((len(vertices)-len(faces),3),9*base.n)))
        names.text((9,225*row+6),label,fill='#e9ddc8')
        trial=dict(name=label,**parameters,poses=[])
        for column,pose in enumerate(conditions):
            form,orient=vertices,directions
            for i,clock in enumerate(pose):
                active=layer_mask(tag,room.n,1,i-1)
                form,orient=transform(form,orient,active,1,clock*np.pi/2)
            apparent=room.render(form,orient)
            opacity=room.finite_shadow.copy()
            if row==0:
                exact.append(opacity)
            added=(opacity-exact[column])>.1
            score=metrics((opacity[None]>=.5),(exact[column][None]>=.5))[0]
            pic=apparent.resize((373,210),Image.Resampling.LANCZOS)
            panel.paste(pic,(379*column,225*row+17))
            trial['poses'].append(dict(angles=pose,projection_iou=float(score),
                                       additional_opacity_over_10pct=int(added.sum()),
                                       coverage=room.projection_in_camera(),
                                       visual_overlap=room.occluded_wall_fraction))
        proof.append(trial)
        print(trial,flush=True)
    panel.save(out/'support-compared.jpg',quality=93)
    report=dict(central_ray_screened=64, emitter_rays=13,candidates=len(choices),
                scale_mm=1.6, selected=proof,framing_assumes_support_continues_off_camera=True)
    additional=[]
    for length,angle,radius in ((3.25,(0.,0.),.82),(3.25,(0.,0.),1.47),(3.25*.91,(0.,0.),.82),
                                (3.25*1.09,(0.,0.),.82),(3.25,(-.68,.52),.82),(3.25,(.72,-.57),.82)):
        tilt=np.asarray(TILT)+angle
        trial=Scene(base.n,faces,normals,base.color,(100,56),1,'gallery',tilt=tilt,
                    point_distance=length,source_radius=radius)
        trial.wall=camera['wall_widths']*trial.n
        entry=dict(distance_mm=length*base.n*1.6,axis_offset_degrees=angle,radius_mm=radius*1.6,
                   coaxial=pupil_support(trial,faces,slots,shaft,plain[2][0]),
                   angled=pupil_support(trial,faces,slots,shaft,tilted[2][0]))
        additional.append(entry)
        print(entry,flush=True)
    report['finite_light_64_poses']=additional
    (out/'fixture-study.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sculpture',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.sculpture,a.camera,a.out)
