"""Compare one opaque and three absorptive treatments of the same turning sculpture."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from cinematic_take import ease
from current_study import TILT
from render import FPS,load_model,transform
from search import layer_mask


PIGMENTS={
    'slate / amber / lilac': np.array([[11.,4.8,3.5],[3.,8.,15.],[8.,12.,4.]]),
    'copper / ash / petrol': np.array([[2.0,8.4,16.],[7.6,6.5,8.1],[14.,5.4,2.4]]),
    'ink / ice / rose': np.array([[15.,14.,10.],[12.,4.,2.],[2.,12.,5.]]),
}


def run(model,camera,out):
    info,scene,tags,_,_=load_model(model,.082,(804,452),1,.62,'gallery',solid_slabs=True,
                                  tilt=TILT,protect_thin=True,soft_normals=True,framing=camera)
    scene.environment='plaster'
    scene.wall_fold=np.tan(np.deg2rad(-31.))
    scene.wall_fold_center=scene.wall*scene.light_slope[0]
    scene.ppu*=.86
    region=np.column_stack([layer_mask(tags,scene.n,1,i) for i in (-1,0,1)])
    states=(info['rear_fan']['rear_before'],
            [0,3,1.5],info['rear_fan']['rear_after'],[2,3,2])
    poses=[]
    for key in states:
        faces,normal=scene.faces,scene.normal
        for depth,quarter in enumerate(key):
            faces,normal=transform(faces,normal,region[:,depth],1,quarter*np.pi/2)
        poses.append((faces,normal))
    styles={'opaque':None,**PIGMENTS}
    out.mkdir(parents=True,exist_ok=True)
    overview=Image.new('RGB',(1510,238*len(styles)),'#18262c')
    graph=ImageDraw.Draw(overview)
    outcomes=[]
    for row,(title,palette) in enumerate(styles.items()):
        scene.colored_shadow=palette is not None
        scene.pigments=(region@palette) if palette is not None else None
        scene.prepare_satin()
        scene.prepare_canvas()
        measurements=[]
        for col,(faces,normals) in enumerate(poses):
            image=scene.render(faces,normals)
            photo=image.resize((373,210),Image.Resampling.LANCZOS)
            overview.paste(photo,(378*col,238*row+19))
            if palette is not None:
                measurements.append(scene.wall_color_transfer.copy())
            if col in (0,2):
                image.save(out/f'palette-{row}-pose-{col}.png')
        graph.text((10,238*row+5),title,fill='#efe5ce')
        result=dict(name=title)
        if palette is not None:
            seen=measurements[0]
            changed=measurements[2]
            result.update(mean_transmission_change_over_affected_area=float(
                abs(seen-changed)[(seen<.96).any(2)|(changed<.96).any(2)].mean()),
                pigment_coefficients=palette.tolist())
            each=[]
            faces,normals=poses[0]
            for depth in range(3):
                solo=palette.copy()
                solo[np.arange(3)!=depth]=0.
                scene.pigments=region@solo
                scene.render(faces,normals)
                each.append(scene.wall_color_transfer.copy())
            predicted=np.prod(each,axis=0)
            result['mean_overlap_error']=float(abs(predicted-seen).mean())
            result['overlapping_color_rays']=int((np.sum([v.mean(2)<.87 for v in each],axis=0)>1).sum())
        outcomes.append(result)
        print(result,flush=True)
    overview.save(out/'colored-walls.jpg',quality=94)
    (out/'pigment-test.json').write_text(json.dumps(outcomes,indent=2),encoding='utf-8')


def film(model,camera,out,mode,palette,density):
    size=(1280,720)
    info,scene,tags,_,_=load_model(model,.082,size,1,.62,'gallery',solid_slabs=True,
                                  tilt=TILT,protect_thin=True,soft_normals=True,framing=camera,
                                  penumbra=.20)
    scene.environment='limestone'
    scene.wall_fold=np.tan(np.deg2rad(-31.))
    scene.wall_fold_center=scene.wall*scene.light_slope[0]
    scene.ppu*=.92
    scene.colored_shadow=True
    scene.translucent_body=mode=='glass'
    zones=np.column_stack([layer_mask(tags,scene.n,1,i) for i in (-1,0,1)])
    scene.pigments=zones@(density*PIGMENTS[palette])
    scene.prepare_satin()
    scene.prepare_canvas()
    body,normal=scene.faces,scene.normal
    for i,quarter in enumerate(info['phase_angles']):
        body,normal=transform(body,normal,zones[:,i],1,quarter)
    actions=(2,1,0)
    turns=(35,30,32)
    waits=(34,27,24,39)
    out.mkdir(parents=True,exist_ok=True)
    clip=out/'CURRENTS_IN_COLOR.mp4'
    pipe=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720',
                           '-r',str(FPS),'-i','-','-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
                           '-movflags','+faststart',str(clip)],stdin=subprocess.PIPE)
    shots=[]
    try:
        for i,wait in enumerate(waits):
            still=scene.render(body,normal)
            still.save(out/f'hold-{i}.png')
            shots.append(dict(state=i,shown_in_camera=scene.projection_in_camera(),
                              shadow_occluded_by_object=scene.occluded_wall_fraction))
            frame=still.tobytes()
            for _ in range(wait):
                pipe.stdin.write(frame)
            if i==len(actions):
                break
            moving=zones[:,actions[i]]
            fixed=scene.fixed_piece_buffers(body,moving)
            sign=-1 if i==1 else 1
            for step in range(turns[i]):
                angle=sign*ease((step+1)/(turns[i]+1))*np.pi/2
                shape,facing=transform(body,normal,moving,1,angle)
                pipe.stdin.write(scene.render(shape,facing,fixed=fixed).tobytes())
            body,normal=transform(body,normal,moving,1,sign*np.pi/2)
            print('Colored quarter turn',i+1,flush=True)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError('The colored take failed to encode.')
    finally:
        if pipe.poll() is None:
            pipe.stdin.close()
            pipe.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(clip),'-f','null','-'],check=True)
    report=dict(frames=sum(turns)+sum(waits),mode=mode,palette=palette,density=density,
                held_poses=shots,receiver_fold_degrees=-31)
    (out/'film-check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sculpture',type=Path)
    p.add_argument('camera',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--film',choices=('glass','matte'))
    p.add_argument('--palette',choices=PIGMENTS,default='ink / ice / rose')
    p.add_argument('--density',type=float,default=1.62)
    a=p.parse_args()
    if a.film:
        if a.density<=0:
            p.error('Pigment density must be positive.')
        film(a.sculpture,a.camera,a.out,a.film,a.palette,a.density)
    else:
        run(a.sculpture,a.camera,a.out)
