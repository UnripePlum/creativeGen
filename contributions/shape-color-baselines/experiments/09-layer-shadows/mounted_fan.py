"""Film the pierced rear layer on a short shaft, with an optional wall mount."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image,ImageDraw

from cinematic_take import ease
from demo_spindle import tube
from render import FPS,Scene,load_model,movement_score,transform
from search import layer_mask


TILT=(8.2,3.1)


def mount(sculpt,camera,has_wall_support):
    n=sculpt.n
    depth=sculpt.faces[...,1]
    lower,upper=float(depth.min()-.064*n),float(depth.max()+.053*n)
    pin,normal=tube((0,lower,0),(0,upper,0),1.24)
    pins=[pin]
    normals=[normal]
    if has_wall_support:
        slope=sculpt.light_slope
        reference=-upper*slope
        wall=camera['wall_widths']*n
        angle=np.tan(np.deg2rad(camera.get('wall_fold_degrees',0)))
        corner=camera.get('wall_fold_x_widths',0)*n
        boundary=np.array([(wall+side*angle*(reference[0]-corner))/(1-side*angle*slope[0])
                           for side in (-1,1)])
        probable=reference[0]+boundary*slope[0]-corner
        endpoint_y=float(boundary[np.flatnonzero(probable*np.array([-1,1])>=-1e-8)].min())
        ending_x,ending_z=reference+endpoint_y*slope
        bracket,facing=tube((0,upper-.10,0),(ending_x,endpoint_y,ending_z),1.02)
        pins.append(bracket)
        normals.append(facing)
    return np.concatenate(pins),np.concatenate(normals)


def position(scene,settings,yaw,pitch):
    n=scene.n
    scene.camera_angles(yaw,pitch)
    scene.focal_x=settings['center_x_widths']*n
    scene.focal_z=settings['center_z_widths']*n
    scene.ppu=scene.height/(settings['view_height_widths']*n)
    scene.lens_distance=settings.get('lens_distance_widths',0.)*n
    scene.wall=settings['wall_widths']*n
    scene.wall_fold=np.tan(np.deg2rad(settings.get('wall_fold_degrees',0.)))
    scene.wall_fold_center=settings.get('wall_fold_x_widths',0.)*n
    scene.prepare_canvas()


def stage(model,camera,dimensions,samples,wall_support):
    info,shape,tags,_,_=load_model(model,.082,dimensions,1,.62,'gallery',solid_slabs=True,soft_normals=True,
                                   framing=camera,tilt=TILT,protect_thin=True)
    settings=json.loads(camera.read_bytes())
    pin,normal=mount(shape,settings,wall_support)
    body,orient=shape.faces,shape.normal
    for layer,angle in enumerate(info['phase_angles']):
        active=layer_mask(tags,shape.n,1,layer-1)
        body,orient=transform(body,orient,active,1,angle)
    pieces=len(body)
    volume,shade=np.concatenate((body,pin)),np.concatenate((orient,normal))
    color=np.r_[shape.color,np.full(len(pin),2)]
    scene=Scene(shape.n,volume,shade,color,dimensions,samples,'gallery',.28,TILT)
    scene.environment='plaster'
    scene.prepare_satin()
    position(scene,settings,settings['azimuth'],settings['elevation'])
    fixed_tags=np.concatenate((tags,np.full((len(pin),3),-5*shape.n)))
    depth_indexes=[layer_mask(fixed_tags,shape.n,1,layer-1) for layer in range(3)]
    return scene,volume,shade,depth_indexes,pieces,settings


def measure(scene,body,body_size):
    live=scene.shadow.copy()
    coordinates=scene.light_coordinates(body.reshape(-1,3))
    bare,_=scene.raster_subset(coordinates,np.arange(body_size*2),scene.light_size,scene.light_size)
    bare=bare<scene.wall
    if (bare&~live).any():
        raise RuntimeError('Adding the fixture removed a projected ray.')
    spill=live&~bare
    return dict(shadow_digest=hashlib.sha256(live.tobytes()).hexdigest(),bare_samples=int(bare.sum()),
                fixture_spill_samples=int(spill.sum()),coverage=scene.projection_in_camera(),
                self_occlusion=scene.occluded_wall_fraction)


def preview(model,framing,out):
    out.mkdir(parents=True,exist_ok=True)
    strip=Image.new('RGB',(1328,793),'#17232a')
    title=ImageDraw.Draw(strip)
    checks={}
    for i,support in enumerate((False,True)):
        scene,body,normal,depth,body_size,_=stage(model,framing,(662,372),1,support)
        name='Wall bracket' if support else 'Short shaft'
        for j,part in enumerate((0.,1.)):
            shape,orient=transform(body,normal,depth[-1],1,part*np.pi/2)
            picture=scene.render(shape,orient)
            strip.paste(picture,(664*j,24+384*i))
            title.text((664*j+11,8+384*i),f'{name} · {int(part*90)}°',fill='#f0e4cb')
            checks[f'{name} {int(part*90)}°']=measure(scene,shape,body_size)
    strip.save(out/'mount-compare.jpg',quality=93)
    (out/'mount-compare.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(json.dumps(checks),flush=True)


def film(model,framing,out,dimensions,wall_support):
    out.mkdir(parents=True,exist_ok=True)
    scene,body,normal,depth,body_size,frame=stage(model,framing,dimensions,2,wall_support)
    stay=[59,48,39]
    travel=[32,24]
    commands=[(1,1,1),(1,0,1)]
    total=sum(stay)+sum(travel)
    film_path=out/'CURRENTS_REAR_WINDOW.mp4'
    report=[]
    with TemporaryDirectory(dir=out) as tmp:
        cue=Path(tmp)/'score.wav'
        events=[(stay[0]+travel[0],392),(sum(stay[:-1])+sum(travel),523.25)]
        movement_score(cue,total,events,travel,stay,commands,'tidal')
        w,h=dimensions
        command=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}',
                 '-framerate',str(FPS),'-i','-','-i',str(cue),'-c:v','libx264','-crf','16','-pix_fmt','yuv420p',
                 '-c:a','aac','-b:a','160k','-movflags','+faststart',str(film_path)]
        encoder=subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            last=None
            for i in range(stay[0]):
                amount=ease(np.clip((i-3)/37,0.,1.))
                if amount!=last:
                    position(scene,frame,frame['azimuth']+10*(1-amount),frame['elevation']+2*(1-amount))
                    photo=scene.render(body,normal)
                    report.append(dict(camera_frame=i,**measure(scene,body,body_size)))
                encoder.stdin.write(photo.tobytes())
                if i in (0,37,58):
                    photo.save(out/f'open-{i}.png')
                last=amount
            if len({row['shadow_digest'] for row in report})!=1:
                raise RuntimeError('Camera movement changed the light-ray occlusion.')
            for stage_id,layer_index in enumerate((2,1)):
                mask=depth[layer_index]
                fixed=scene.fixed_piece_buffers(body,mask)
                for i in range(travel[stage_id]):
                    angle=ease((i+1)/(1+travel[stage_id]))*np.pi/2
                    shape,orient=transform(body,normal,mask,1,angle)
                    encoder.stdin.write(scene.render(shape,orient,fixed=fixed).tobytes())
                body,normal=transform(body,normal,mask,1,np.pi/2)
                still=scene.render(body,normal)
                report.append(dict(after_moved_layer=layer_index,**measure(scene,body,body_size)))
                still.save(out/f'hold-{stage_id+1}.png')
                for _ in range(stay[stage_id+1]):
                    encoder.stdin.write(still.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('The rear-layer film did not encode.')
        finally:
            if encoder.poll() is None:
                encoder.stdin.close()
                encoder.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(film_path),'-f','null','-'],check=True)
    info=dict(duration=total/FPS,frames=total,has_wall_support=wall_support,checks=report)
    (out/'film-check.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(total,'frames rendered and decoded',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--movie',action='store_true')
    p.add_argument('--wall-support',action='store_true')
    p.add_argument('--size',nargs=2,type=int,default=(1280,720))
    a=p.parse_args()
    if a.movie:
        film(a.model,a.camera,a.out,tuple(a.size),a.wall_support)
    else:
        preview(a.model,a.camera,a.out)
