"""Render the eclipse and the four independent rim apertures from one camera."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from corner_stage import Corner,ease
from search import rotate


def slab_mesh(points,n):
    centers=(points+n//2)//(n//3)-1
    y_slot=centers[:,1]
    positions=points+n//2+1
    filled=np.zeros((n+2,)*3,bool)
    filled[tuple(positions.T)]=True
    faces,normals,labels=[],[],[]
    for axis in range(3):
        tangent,bitangent=(axis+1)%3,(axis+2)%3
        for sign in (-1,1):
            neighbor=positions.copy()
            neighbor[:,axis]+=sign
            outside=~filled[tuple(neighbor.T)]
            if axis==1:
                end=0 if sign<0 else n//3-1
                outside|=((positions[:,1]-1)%(n//3))==end
            offsets=np.zeros((4,3),np.float32)
            offsets[:,axis]=sign*.5
            offsets[:,tangent]=(-.5,.5,.5,-.5)
            offsets[:,bitangent]=(-.5,-.5,.5,.5)
            quads=points[outside,None,:]+offsets
            anchor=y_slot[outside,None]*(n//3)
            quads[...,1]=anchor+(quads[...,1]-anchor)*(1.-.14/(n//3))
            direction=np.zeros((int(outside.sum()),3),np.float32)
            direction[:,axis]=sign
            faces.append(quads)
            normals.append(direction)
            labels.append(y_slot[outside]+1)
    return np.concatenate(faces),np.concatenate(normals),np.concatenate(labels)


def run(args):
    data=json.loads((args.study/'study.json').read_bytes())
    if any(data['eclipse_changed_pixels']) or data['rotor_components']!=1:
        raise ValueError('The exhibit requires a connected rotor and an unchanged eclipse path')
    with np.load(args.study/'cube.npz') as tape:
        points=tape['points']
    args.out.mkdir(parents=True,exist_ok=True)
    n=data['n']
    faces,normals,parts=slab_mesh(points,n)
    slabs=[faces[parts==i,:,1] for i in range(3)]
    axial_gap=min(float(right.min()-left.max()) for left,right in zip(slabs,slabs[1:]))
    if axial_gap<=0.:
        raise RuntimeError('The fixed slabs touch the rotor along its rotation axis')
    windows=[((.66/3,0.),(.449/3,.449/3),False),((0.,.425),(.155,.063),True)]
    scene=Corner(n,faces,normals,parts,tuple(args.size),90.,False,44.,13.,args.span,False,0.,
                 args.lens,'limestone',args.wall,0.,windows=windows,tilt=(0.,0.))
    point_distance=data['right_beam'].get('point_distance',0.)
    if point_distance:
        scene.sources=((0.,0.),(point_distance,.425))
        scene.prepare_canvas()
    active=parts==1
    encoder=None
    checks=[]
    frames=0

    def draw(angle,repeats=1,record=False):
        nonlocal frames
        posed,directions=faces.copy(),normals.copy()
        posed[active]=rotate(faces[active].reshape(-1,3),1,np.deg2rad(angle)).reshape((-1,4,3))
        directions[active]=rotate(normals[active],1,np.deg2rad(angle))
        image=scene.render(posed,directions,audit=record)
        if record:
            image.save(args.out/f'stop-{int(angle):03d}.png')
            np.savez_compressed(args.out/f'wall-{int(angle):03d}.npz',occlusion=np.stack(scene.masks))
            checks.append(dict(angle=angle,visible=scene.visible_projection.copy(),
                               coverage=scene.projection_coverage.copy()))
            print(checks[-1],flush=True)
        if encoder:
            encoder.stdin.write(image.tobytes()*repeats)
            frames+=repeats
        return image

    if args.movie:
        video=args.out/'ECLIPSE_TWO_WALLS.mp4'
        width,height=args.size
        encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
            '-video_size',f'{width}x{height}','-framerate','24','-i','-', '-an','-c:v','libx264','-crf','16',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
        try:
            beginning=draw(0,28,True)
            for current in range(0,360,90):
                for sample in np.linspace(0.,1.,args.turn_frames+2)[1:-1]:
                    draw(current+90*ease(sample))
                tail=draw(current+90,24,True)
            end_gap=np.max(np.abs(np.asarray(beginning,dtype=int)-np.asarray(tail,dtype=int)))
            assert end_gap<=1
        finally:
            encoder.stdin.close()
            if encoder.wait()!=0:
                raise RuntimeError('Failed to encode the four quarter turns')
        subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
    else:
        images=[draw(angle,record=True) for angle in (0,54,90,126,180,270)]
        tile=(480,270)
        contact=Image.new('RGB',(tile[0]*2,tile[1]*3),'#1b2227')
        for i,image in enumerate(images):
            contact.paste(image.resize(tile,Image.Resampling.LANCZOS),(i%2*tile[0],i//2*tile[1]))
        contact.save(args.out/'six-views.jpg',quality=95)
    metadata=dict(screens=checks,frames=frames,rigid_sections=3,angles=(0,90,180,270,360),
                  axial_face_gap=axial_gap,rear_light_distance=point_distance,dimensions=args.size,
                  wall=args.wall,span=args.span,lens=args.lens)
    (args.out/'corner.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',type=int,nargs=2,default=(960,540))
    parser.add_argument('--turn-frames',type=int,default=25)
    parser.add_argument('--wall',type=float,default=2.13)
    parser.add_argument('--span',type=float,default=2.27)
    parser.add_argument('--lens',type=float,default=10.)
    parser.add_argument('--movie',action='store_true')
    args=parser.parse_args()
    run(args)
