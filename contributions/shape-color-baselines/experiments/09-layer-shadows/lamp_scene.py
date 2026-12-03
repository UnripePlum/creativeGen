"""Open a Currents take wide enough to see the same LED that casts the wall shadow."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from cinematic_take import ease
from current_study import TILT
from currents_lamp import rescale
from demo_spindle import tube
from front_mount import mesh_triangles
from render import FPS,Scene,e04,load_model,movement_score,transform
from search import layer_mask


def housing(room):
    distance=room.light_distance
    aperture=np.r_[-distance*room.light_slope[0],-distance,-distance*room.light_slope[1]]
    n=room.n
    charcoal=(39,49,53)
    brass=(101,88,63)
    world=[]
    for front,back,radius,tone in ((.002,.025,.105,brass),(.025,.284,.121,charcoal),
                                   (.283,.307,.115,(31,41,43)),(.001,.003,.076,(47,52,49)),
                                   (-.001,.001,.009,(255,219,145))):
        outer=aperture+np.array([0.,-back*n,0.])
        inner=aperture+np.array([0.,-front*n,0.])
        geometry,normal=tube(outer,inner,n*radius,sides=64)
        world.append((geometry,normal,np.array(tone)))
    stem=aperture-np.array([0.,.16*n,.086*n])
    down=stem.copy()
    down[2]=room.floor
    foot=down.copy()
    foot[2]-=.025*n
    leg,normal=tube(down,stem,.026*n)
    plinth,support=tube(foot,down+[0.,0.,.025*n],.165*n,sides=64)
    world.extend([(leg,normal,np.array([54.,62.,62.])),(plinth,support,np.array([56.,63.,61.]))])
    return world,aperture


def backdrop(room,metal):
    forms=np.concatenate([shape for shape,_,_ in metal])
    normals=np.concatenate([direction for _,direction,_ in metal])
    colors=np.concatenate([np.repeat(color[None],len(shape),axis=0) for shape,_,color in metal])
    coords=room.view_coordinates(forms.reshape(-1,3))
    tri=mesh_triangles(forms)
    depth,which=e04.rasterize(coords,tri,room.width,room.height)
    hit=(depth<room.canvas_depth)&(which<len(tri))
    face=(which[hit]//2)
    falloff=normals[face]@np.array([-.43,-.33,.78])
    tint=.66+.38*np.maximum(falloff,0.)
    matte=colors[face]*tint[:,None]+np.maximum(falloff[:,None],0.)*np.array([21.,20.,15.])
    emit=colors[face,0]>220
    matte[emit]=colors[face][emit]
    room.background[hit]=matte.clip(0,255).astype(np.uint8)
    room.canvas_depth[hit]=depth[hit]
    outside=~hit[room.receives_shadow]
    room.rows,room.cols=room.rows[outside],room.cols[outside]
    room.receives_shadow&=~hit


def camera(room, body, metal, wide, progress):
    angle=-49+15*progress
    room.camera_angles(angle,8.1-1.9*progress)
    # The broad frame includes the fixture. The second frame emphasizes the sculpture and wall.
    x,z=room.light_plane(body[:,0],body[:,2],body[:,1])
    factor=1+room.wall/room.light_distance
    wall=np.stack((x*factor+room.wall*room.light_slope[0],np.full(len(x),room.wall),
                   z*factor+room.wall*room.light_slope[1]),axis=1)
    nodes=np.concatenate((body,wall,wide))@np.stack((room.right,room.up),axis=1)
    essential=nodes[:len(body)+len(wall)]
    lower=(1-progress)*nodes.min(0)+progress*essential.min(0)
    upper=(1-progress)*nodes.max(0)+progress*essential.max(0)
    room.focal_x,room.focal_z=(lower+upper)*.5
    span=np.max((upper-lower)/np.array([.86*room.width/room.height,.81]))
    room.ppu=room.height/span
    room.prepare_canvas()
    backdrop(room,metal)


def run(model,framing,out,width,height):
    info,scene,tags,_,_=load_model(model,.082,(width,height),1,.62,'gallery',solid_slabs=True,
                                   tilt=TILT,protect_thin=True,soft_normals=True,framing=framing)
    n=scene.n
    shape,direction=rescale(scene.faces,scene.normal,3.25*n)
    flags=[layer_mask(tags,n,1,i) for i in (-1,0,1)]
    for mask,angle in zip(flags,info['phase_angles']):
        shape,direction=transform(shape,direction,mask,1,angle)
    initial=np.array([0.,shape[...,1].min()-.047*n,0.])
    following=np.array([0.,shape[...,1].max()+.058*n,0.])
    axle,axle_direction=tube(initial,following,1.24)
    shape=np.concatenate((shape,axle))
    direction=np.concatenate((direction,axle_direction))
    flags=[np.r_[zone,np.zeros(len(axle),dtype=bool)] for zone in flags]
    colors=np.r_[scene.color,np.full(len(axle),2)]
    glass=Scene(n,shape,direction,colors,(width,height),2,'gallery',penumbra=.27,tilt=TILT,
                point_distance=3.25,source_radius=.82)
    glass.environment='plaster'
    glass.wall=1.63*n
    glass.prepare_satin()
    metal,aperture=housing(glass)
    samples=np.concatenate([faces.reshape(-1,3) for faces,_,_ in metal])
    body=shape.reshape(-1,3)
    radius=np.hypot(body[:,0],body[:,2]).max()
    safety_box=np.array([[x,y,z] for x in (-radius,radius)
                        for y in (body[:,1].min(),body[:,1].max()) for z in (-radius,radius)])
    moves=[(1,1,1),(1,0,-1),(1,-1,1)]
    intro=59
    holds=[23,32,23,34]
    turns=[24,24,24]
    total=intro+sum(holds)+sum(turns)
    out.mkdir(parents=True,exist_ok=True)
    result=out/'CURRENTS_LIGHT_SOURCE.mp4'
    frames=[]
    with TemporaryDirectory(dir=out) as scratch:
        sound=Path(scratch)/'movement.wav'
        audio_holds=holds.copy()
        audio_holds[0]+=intro
        detections=[(intro+sum(holds[:k])+sum(turns[:k]),220+44*k) for k in range(1,4)]
        movement_score(sound,total,detections,turns,audio_holds,moves,'tidal')
        render=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
                                 '-r',str(FPS),'-i','-','-i',str(sound),'-c:v','libx264','-c:a','aac',
                                 '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(result)],stdin=subprocess.PIPE)
        try:
            seen=[]
            for j in range(intro):
                p=ease(np.clip((j-14)/(intro-21),0,1))
                camera(glass,safety_box,metal,samples,p)
                image=glass.render(shape,direction)
                seen.append(glass.wall_mask().tobytes())
                if j in (0,29,58):
                    image.save(out/f'approach-{j}.png')
                render.stdin.write(image.tobytes())
            first_fixed=all(item==seen[0] for item in seen)
            for state,hold in enumerate(holds):
                image=glass.render(shape,direction)
                image.save(out/f'pose-{state}.png')
                frames.append(dict(state=state,coverage=glass.projection_in_camera(),
                             occlusion=glass.occluded_wall_fraction,wall_area=int(glass.wall_mask().sum())))
                for _ in range(hold):
                    render.stdin.write(image.tobytes())
                if state==len(moves):
                    break
                moving=flags[moves[state][1]+1]
                sign=moves[state][2]
                fixed=glass.fixed_piece_buffers(shape,moving)
                for tick in range(turns[state]):
                    angle=ease((tick+1)/(turns[state]+1))*sign*np.pi/2
                    lattice,norm=transform(shape,direction,moving,1,angle)
                    render.stdin.write(glass.render(lattice,norm,fixed=fixed).tobytes())
                shape,direction=transform(shape,direction,moving,1,sign*np.pi/2)
                print('Turn',state+1,flush=True)
            render.stdin.close()
            if render.wait():
                raise RuntimeError('The lamp take failed to encode.')
        finally:
            if render.poll() is None:
                render.stdin.close()
                render.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(result),'-f','null','-'],check=True)
    summary=dict(frames=total,duration=total/FPS,emitter_grid=aperture.tolist(),constant_intro_shadow=first_fixed,
                 finite_emitter_rays=13,wall_distance_grid=glass.wall,proof_poses=frames)
    (out/'light-source-film.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sculpture',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--size',nargs=2,type=int,default=(1280,720))
    a=p.parse_args()
    run(a.sculpture,a.camera,a.out,*a.size)
