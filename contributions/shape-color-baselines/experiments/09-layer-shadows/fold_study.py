"""Cast one sculpture's shadows onto two fixed wall planes and compare viewpoints."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from cinematic_take import ease
from render import FPS,load_model,movement_score,transform
from search import layer_mask,rotate


def face_check(scene,mesh):
    r,c=np.nonzero(scene.shadow)
    start_x=scene.light_origin[0]+c/scene.light_step
    start_z=scene.light_origin[1]-r/scene.light_step
    y=scene.folded_depth(start_x,0.,scene.light_slope[0],1.) if scene.wall_fold else np.full(len(r),scene.wall)
    x=start_x+y*scene.light_slope[0]
    z=start_z+y*scene.light_slope[1]
    predicted=scene.wall+scene.wall_fold*abs(x-scene.wall_fold_center)
    np.testing.assert_allclose(y,predicted,rtol=0.,atol=1e-8)
    subject_x,subject_z=scene.light_plane(x,z,y)
    np.testing.assert_allclose(subject_x,start_x,rtol=0.,atol=1e-8)
    np.testing.assert_allclose(subject_z,start_z,rtol=0.,atol=1e-8)
    margin=float(y.min()-mesh[...,1].max())
    if margin<=0:
        raise ValueError('A cast meets a receiver before passing the complete sculpture.')
    tags=x<scene.wall_fold_center
    passes=[int(tags.sum()),int((~tags).sum())]
    shadow_on_screen=scene.shadow[scene.rows,scene.cols]
    return dict(plane_samples=passes,ray_hash=hashlib.sha256(scene.shadow.tobytes()).hexdigest(),
                y_margin=margin,actual_shadow_pixels_on_screen=int(shadow_on_screen.sum()),
                frame_coverage=scene.projection_in_camera(),overlap=scene.occluded_wall_fraction)


def stage_for(model,camera,file,dimensions,environment,solid,tilt,clearance):
    file.write_text(json.dumps(camera,indent=2),encoding='utf-8')
    metadata,scene,slots,_,_=load_model(model,clearance,dimensions,1,.62,'gallery',solid_slabs=solid,
                                       signed=not solid,tilt=tilt,framing=file,protect_thin=True,soft_normals=True,penumbra=.29)
    scene.environment=environment
    scene.prepare_satin()
    scene.prepare_canvas()
    return metadata,scene,slots


def show(model,framing,out,solid,tilt,clearance,environment):
    layout=json.loads(framing.read_bytes())
    layout['view_height_widths']=max(1.51,layout['view_height_widths'])
    layout['center_x_widths']+=.055
    layout['wall_fold_x_widths']=layout['wall_widths']*np.tan(np.deg2rad(tilt[0]))
    angles=(0,32,-31,48)
    cameras=(layout['azimuth']-3,layout['azimuth']+13)
    out.mkdir(parents=True,exist_ok=True)
    report=[]
    reference={}
    contact=Image.new('RGB',(1416,len(angles)*570),'#1b2428')
    draw=ImageDraw.Draw(contact)
    for i,fold in enumerate(angles):
        draw.text((15,8+i*570),('Flat receiver' if not fold else f'Two walls · fold {fold}°'),fill='#eee8d7')
        specs=[]
        for side,yaw in enumerate(cameras):
            active={**layout,'azimuth':yaw,'wall_fold_degrees':fold}
            stored=out/f'fold-{fold}-camera-{side+1}.json'
            info,scene,tags=stage_for(model,active,stored,(680,383),environment,solid,tilt,clearance)
            proof=info['checkpoints'][:3]
            faces,normals=scene.faces,scene.normal
            for state in range(proof[-1]+1):
                if state in proof:
                    picture=scene.render(faces,normals)
                    stat=face_check(scene,faces)
                    if i==0 and side==0:
                        reference[state]=stat['ray_hash']
                    if stat['ray_hash']!=reference[state]:
                        raise RuntimeError('Moving the receiver changed what light rays enter it.')
                    stat.update(degrees=fold,view_yaw=yaw,state=state,camera=stored.name)
                    specs.append(stat)
                    col=proof.index(state)
                    tile=picture.resize((470,265),Image.Resampling.LANCZOS)
                    contact.paste(tile,(472*col,24+i*570+side*269))
                    if col==1:
                        picture.save(out/f'fold-{fold}-side-{side+1}.png')
                if state==proof[-1]:
                    break
                axis,layer,sign=info['moves'][state]
                moving=layer_mask(tags,scene.n,axis,layer)
                faces,normals=transform(faces,normals,moving,axis,sign*np.pi/2)
                tags[moving]=np.rint(rotate(tags[moving],axis,sign*np.pi/2)).astype(tags.dtype)
        report.extend(specs)
    contact.save(out/'folded-light-comparison.jpg',quality=90)
    (out/'fold-audit.json').write_text(json.dumps(dict(checks=report,stable_ray_hash_across_cameras_and_receivers=True,
                                                     light_tilt=tilt,match_mesh=str(model)),indent=2),encoding='utf-8')
    print('Verified',len(report),'casts and',len(reference),'unchanged poses',flush=True)


def short_film(model,framing,out,solid,tilt,clearance,environment,dimensions):
    destination=out/'WALL_FOLD.mp4'
    out.mkdir(parents=True,exist_ok=True)
    base=json.loads(framing.read_bytes())
    info,scene,tags=stage_for(model,base,out/'camera.json',dimensions,environment,solid,tilt,clearance)
    moves=info['moves'][:3]
    holds=[61,22,20,46]
    motion=[18,16,18]
    marks=np.cumsum(np.array(holds[:-1])+motion)
    total=sum(holds)+sum(motion)
    rows=[]
    with TemporaryDirectory(dir=out) as temp:
        score=Path(temp)/'wall.wav'
        movement_score(score,total,[(int(i),0.) for i in marks],motion,holds,moves,'tidal')
        w,h=dimensions
        ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
                             '-video_size',f'{w}x{h}','-framerate',str(FPS),'-i','-','-i',str(score),
                             '-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-c:a','aac','-b:a','160k',
                             '-movflags','+faststart',str(destination)],stdin=subprocess.PIPE)
        body,normal=scene.faces,scene.normal
        try:
            reference_hash=None
            previous=None
            for i in range(holds[0]):
                fraction=ease(np.clip((i-5)/42,0,1))
                if previous!=fraction:
                    yaw=base['azimuth']+13*(1-fraction)
                    scene.camera_angles(yaw,base['elevation']+3*(1-fraction))
                    scene.prepare_canvas()
                    pixels=scene.render(body,normal)
                    audit=face_check(scene,body)
                    reference_hash=reference_hash or audit['ray_hash']
                    if audit['ray_hash']!=reference_hash:
                        raise ValueError('Moving the camera affected the shadow rays.')
                ff.stdin.write(pixels.tobytes())
                rows.append(dict(frame=i,camera_yaw=base['azimuth']+13*(1-fraction),**audit))
                if i in (0,29,60):
                    pixels.save(out/f'opening-{i}.png')
                previous=fraction
            for j,(axis,layer,sign) in enumerate(moves):
                action=layer_mask(tags,scene.n,axis,layer)
                fixed=scene.fixed_piece_buffers(body,action)
                for k in range(motion[j]):
                    angle=sign*np.pi/2*ease((k+1)/(motion[j]+1))
                    moved,direction=transform(body,normal,action,axis,angle)
                    ff.stdin.write(scene.render(moved,direction,fixed).tobytes())
                body,normal=transform(body,normal,action,axis,sign*np.pi/2)
                tags[action]=np.rint(rotate(tags[action],axis,sign*np.pi/2)).astype(tags.dtype)
                still=scene.render(body,normal)
                audit=face_check(scene,body)
                rows.append(dict(turn=j+1,**audit))
                still.save(out/f'hold-{j+1}.png')
                for _ in range(holds[j+1]):
                    ff.stdin.write(still.tobytes())
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError('Could not encode the folded-wall film.')
        finally:
            if ff.poll() is None:
                ff.stdin.close()
                ff.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(destination),'-f','null','-'],check=True)
    report=dict(frames=total,duration=total/FPS,fold_degrees=base.get('wall_fold_degrees',0.),checks=rows)
    (out/'fold-movie.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Rendered and decoded',total,'frames',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--solid',action='store_true')
    p.add_argument('--env',choices=('plaster','bronze','patina'),default='plaster')
    p.add_argument('--tilt',nargs=2,type=float,default=(.65,.55))
    p.add_argument('--clearance',type=float,default=.055)
    p.add_argument('--size',nargs=2,type=int,default=(1280,720))
    p.add_argument('--movie',action='store_true')
    a=p.parse_args()
    parameters=(a.model,a.camera,a.out,a.solid,tuple(a.tilt),a.clearance,a.env)
    if a.movie:
        short_film(*parameters,tuple(a.size))
    else:
        show(*parameters)
