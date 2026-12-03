"""Render the three opaque clock plates and the wall they illuminate."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from scipy import ndimage

from clock_cubies import HAND_RADIUS,SIZE,dial,hand_cutout,rotated

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'09-layer-shadows'))
from render import Scene
from search import rotate


def runs(strip):
    return [tuple(pair) for pair in np.flatnonzero(np.diff(np.r_[False,strip,False])).reshape(-1,2)]


def rectangles(mask):
    active={}
    for y,row in enumerate(mask):
        spans=set(runs(row))
        for left,right in active.keys()-spans:
            yield left,right,active.pop((left,right)),y
        for span in spans:
            active.setdefault(span,y)
    for (left,right),top in active.items():
        yield left,right,top,len(mask)


def plate_mesh(apertures,n,low,high,neighbors=(False,False)):
    solid=np.asarray(apertures)==0
    size=solid.shape[0]
    edges=(np.arange(size+1)/size-.5)*n
    z_edges=-edges
    faces=[]
    normals=[]

    def face(points,normal):
        origin,b,_,d=np.asarray(points)
        along,across=b-origin,d-origin
        nu,nv=np.maximum(1,np.ceil(np.linalg.norm((along,across),axis=1)/4).astype(int))
        for u in range(nu):
            for v in range(nv):
                base=origin+u*along/nu+v*across/nv
                step_u,step_v=along/nu,across/nv
                faces.append((base,base+step_u,base+step_u+step_v,base+step_v))
                normals.append(normal)

    for (y,sign),other in zip(((low,-1),(high,1)),neighbors):
        for left,right,top,bottom in rectangles(solid&~np.asarray(other)):
            x0,x1=edges[[left,right]]
            z0,z1=z_edges[[top,bottom]]
            face(((x0,y,z0),(x1,y,z0),(x1,y,z1),(x0,y,z1)),(0,sign,0))
    for i,row in enumerate(solid):
        prior=solid[i-1] if i else False
        following=solid[i+1] if i+1<size else False
        for neighbor,z,sign in ((prior,z_edges[i],1),(following,z_edges[i+1],-1)):
            for left,right in runs(row&~np.asarray(neighbor)):
                x0,x1=edges[[left,right]]
                face(((x0,low,z),(x1,low,z),(x1,high,z),(x0,high,z)),(0,0,sign))
    for i,col in enumerate(solid.T):
        prior=solid[:,i-1] if i else False
        following=solid[:,i+1] if i+1<size else False
        for neighbor,x,sign in ((prior,edges[i],-1),(following,edges[i+1],1)):
            for top,bottom in runs(col&~np.asarray(neighbor)):
                z0,z1=z_edges[[top,bottom]]
                face(((x,low,z0),(x,low,z1),(x,high,z1),(x,high,z0)),(sign,0,0))
    return np.asarray(faces),np.asarray(normals,dtype=float)


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    plan=args.plan if args.plan else args.output/'study.json'
    states=json.loads(plan.read_bytes())['states']
    centers,glyphs,sector,selector=dial(glyph_scale=1.75,opening_radius=37,with_hand=args.hand)
    if any(ndimage.label(np.asarray(mask)==0)[1]!=1 for mask in (glyphs,sector,selector)):
        raise RuntimeError('An aperture has isolated part of a plate')
    n=48
    geometry=[plate_mesh(mask,n,(i-1.5)*n/3+.46,(i-.5)*n/3-.46)
              for i,mask in enumerate((sector,selector,glyphs))]
    faces=np.concatenate([part[0] for part in geometry])
    normals=np.concatenate([part[1] for part in geometry])
    labels=np.concatenate([np.full(len(part[0]),i) for i,part in enumerate(geometry)])
    scene=Scene(n,faces,normals,labels,tuple(args.size),1,'gallery',penumbra=.042)
    scene.environment='limestone'
    scene.wall=3.4*n
    scene.floor=-.76*n
    scene.ppu=scene.height/(1.69*n)
    scene.focal_x=.49*n
    scene.focal_z=.015*n
    scene.key_disk=(.39,.44)
    scene.camera_angles(-26.,8.)
    scene.prepare_canvas()
    scene.prepare_satin()
    stencil=np.asarray(glyphs)>0
    coordinates=(np.arange(SIZE)+.5-SIZE/2)*n/SIZE
    x0,z0=scene.light_origin
    rows=np.rint((z0+coordinates)*scene.light_step).astype(int)
    cols=np.rint((coordinates-x0)*scene.light_step).astype(int)
    y,x=np.ogrid[:SIZE,:SIZE]
    bounded=(x-SIZE//2)**2+(y-SIZE//2)**2<(.42*SIZE)**2
    hand_region=(x-SIZE//2)**2+(y-SIZE//2)**2<=(HAND_RADIUS+1)**2
    audited=[]
    destinations=[]
    timing=[]
    margins=[]

    def show(a,b,number=None):
        posed,directions=faces.copy(),normals.copy()
        for i,turn in enumerate((a,b)):
            selected=labels==i
            posed[selected]=rotate(faces[selected].reshape(-1,3),1,turn*np.pi/2).reshape((-1,4,3))
            directions[selected]=rotate(normals[selected],1,turn*np.pi/2)
        outline=scene.view_coordinates(posed.reshape(-1,3))[:,:2]
        margin=np.min(np.r_[outline.min(axis=0),np.array((scene.width,scene.height))-outline.max(axis=0)])
        if margin<5:
            raise RuntimeError(f'Cube margin fell to {margin:.1f} pixels')
        margins.append(float(margin))
        visual=scene.render(posed,directions)
        if number is not None:
            expected=stencil&rotated(sector,a)&rotated(selector,b)
            u,v=centers[number-1]
            intended=stencil&((x-u)**2+(y-v)**2<=37**2)
            if args.hand:
                intended|=np.asarray(hand_cutout(number-1))>0
            if not np.array_equal(expected,intended):
                raise RuntimeError(f'The shutters clip or add to {number}')
            cast=~scene.shadow[np.ix_(rows,cols)]&bounded
            overlap=(cast&expected).sum()/(cast|expected).sum()
            yy,xx=np.nonzero(expected)
            receivers=np.column_stack((coordinates[xx],np.full(len(xx),scene.wall),-coordinates[yy]))
            uv=np.rint(scene.view_coordinates(receivers)[:,:2]).astype(int)
            valid=(uv[:,0]>=0)&(uv[:,0]<scene.width)&(uv[:,1]>=0)&(uv[:,1]<scene.height)
            px=uv[valid]
            uncovered=np.count_nonzero(~scene.body[px[:,1],px[:,0]])/len(uv)
            row=dict(number=number,match=float(overlap),visible=float(uncovered))
            if args.hand:
                row['hand_match']=float((cast&expected&hand_region).sum()/((cast|expected)&hand_region).sum())
            audited.append(row)
            filename=args.output/f'cube-{number:02d}.png'
            visual.save(filename)
            destinations.append(filename)
        return visual

    video=args.output/'clock-cube.mp4'
    encoder=None
    if args.movie:
        encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-video_size',f'{scene.width}x{scene.height}','-framerate','24','-i','-','-an',
            '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    try:
        for i,state in enumerate(states):
            a,b=state['quarter_turns']
            still=show(a,b,state['number'])
            if encoder:
                following=states[(i+1)%12]['quarter_turns']
                da=int(following[0]!=a)
                encoder.stdin.write(still.tobytes()*12)
                for phase in np.arange(1,8)/8:
                    t=phase*phase*(3-2*phase)
                    motion=show(a+da*t,b-t)
                    if i==2 and phase==.5:
                        motion.save(args.output/'cube-turning.png')
                    encoder.stdin.write(motion.tobytes())
                timing.append(19)
    finally:
        if encoder:
            encoder.stdin.close()
            if encoder.wait()!=0:
                raise RuntimeError('Clock footage failed to encode')
    if encoder:
        subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
    if min(row['visible'] for row in audited)<.99 or min(row['match'] for row in audited)<.82:
        raise RuntimeError(f'A number is hidden or damaged in the render: {audited}')
    if args.hand and min(row['hand_match'] for row in audited)<.85:
        raise RuntimeError(f'The hour hand was damaged in the render: {audited}')
    sheet=Image.new('RGB',(1440,810),'#2d363b')
    for i,number in enumerate((1,4,8,12)):
        with Image.open(destinations[number-1]) as frame:
            sheet.paste(frame.resize((720,405),Image.Resampling.LANCZOS),((i%2)*720,(i//2)*405))
    sheet.save(args.output/'cube-and-wall.jpg',quality=94)
    (args.output/'stage.json').write_text(json.dumps(
        dict(shots=audited,frames=sum(timing),hour_hand=args.hand,minimum_cube_margin=min(margins)),
        indent=2),encoding='utf-8')
    print(audited,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--size',type=int,nargs=2,default=(960,540))
    parser.add_argument('--movie',action='store_true')
    parser.add_argument('--hand',action='store_true')
    run(parser.parse_args())
