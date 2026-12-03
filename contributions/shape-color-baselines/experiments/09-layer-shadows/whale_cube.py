"""A few-piece alternative: a pierced opaque cube face unfolds into a swimming whale."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from cinematic_take import ease, place
from opaque_reef import CORNERS, NORMALS, N, SIDES, THICK, FoldedCube, read_wall
from readable_reef import masks
from render import FPS, Scene, movement_score
from search import rotate


H = N/2
FACE = -H+.022
DEPTH = .044
Z_GRID,X_GRID = np.indices((N,N))
REST = 15
OPEN = 52
SWIM = 90
END = 20


def tile_solid(mask):
    """Extrude a contiguous stencil; only outside boundaries get edge quads."""
    ys,xs=np.nonzero(mask)
    centers=np.stack((xs-(N-1)*.5,np.full(len(xs),FACE),(N-1)*.5-ys),axis=1)
    corners=CORNERS*np.array((1.,DEPTH,1.))*.5
    padded=np.pad(mask,1)
    keep=np.stack((~padded[ys+1,xs],~padded[ys+1,xs+2],
                   np.ones(len(xs),bool),np.ones(len(xs),bool),
                   ~padded[ys+2,xs+1],~padded[ys,xs+1]),axis=1)
    return (centers[:,None,None,:]+corners[SIDES][None])[keep],np.broadcast_to(NORMALS,(len(xs),6,3))[keep]


def plate(center,dimensions):
    return (CORNERS*np.array(dimensions)*.5+center)[SIDES],NORMALS.copy()


def hinge(body,normals,axis,angle,pivot,shift=(0.,0.,0.)):
    rotated=rotate((body-pivot).reshape(-1,3),axis,angle).reshape(-1,4,3)+pivot+shift
    return rotated,rotate(normals,axis,angle)


class WhaleCube:
    def __init__(self):
        shape=masks(N)[2]
        self.joints=tuple(np.array((x-N//2,FACE,N//2-np.nonzero(shape[:end,x])[0].mean()))
                          for x,end in ((27,31),(43,42)))
        halves=(X_GRID<N//2,X_GRID>=N//2)
        head=(X_GRID<27)&(Z_GRID<31)
        tail=(X_GRID>=43)|((Z_GRID>=42)&(X_GRID>=35))
        regions=[shape&head,shape&~(head|tail),shape&tail]
        if any(ndimage.label(part,np.ones((3,3),dtype=bool))[1]!=1 for part in regions):
            raise ValueError('The head, body and tail must each form an uninterrupted piece.')
        regions.extend(~shape&half for half in halves)
        assert np.all(np.sum(regions,axis=0)==1)
        self.front=[tile_solid(region) for region in regions]
        self.rear=plate((0,H-THICK/2,0),(N,THICK,N))
        self.palette=np.concatenate([np.full(len(faces),material,dtype=np.int32)
                for (faces,_),material in zip(self.front,(0,0,0,0,0))]+[np.full(6,2),np.full(48,2)])

    def geometry(self,t,phase=None):
        pull=ease(np.clip(t/.33,0,1))
        turn=ease(np.clip((t-.22)/.78,0,1))
        side=ease(np.clip((t-.64)/.36,0,1))
        pieces=[]
        for i,(mesh,normal) in enumerate(self.front[:3]):
            # Depth staggers across the three anatomical pieces, so their projected edges can overlap.
            shift=np.array(((1.6,0,0),(0,-1.7,0),(-1.5,-3.4,0))[i])*pull
            if phase is None:
                pieces.append((mesh+shift,normal))
                continue
            root=np.array((1,FACE,3))
            pulse=.5*(1-np.cos(phase))
            bend=.21*pulse*np.sin(phase-.77)
            if i==0:
                mesh,normal=hinge(mesh,normal,1,-.15*pulse*np.sin(phase-.77),self.joints[0])
            elif i==2:
                mesh,normal=hinge(mesh,normal,1,-.39*pulse*np.sin(phase-1.22),self.joints[1])
            mesh,normal=hinge(mesh,normal,1,bend,self.joints[0])
            tilt=.115*pulse*np.sin(phase+.05)
            drift=np.array((4.1*np.sin(phase*.5),0,4.6*pulse*np.sin(phase+.11)))+shift
            pieces.append(hinge(mesh,normal,1,tilt,root,drift))
        for sign,(mesh,normal) in zip((-1,1),self.front[3:]):
            # Slide free of the insert face before pivoting the two negative leaves.
            hinge_point=(sign*H,FACE,0)
            pieces.append(hinge(mesh,normal,2,-sign*side*np.pi/2,hinge_point,
                                 (0,2.5*pull,0)))
        pieces.append(hinge(*self.rear,0,-turn*np.pi/2,(0,H,-H)))
        pieces.append(FoldedCube.rim(.65*turn))
        return tuple(np.concatenate(part) for part in zip(*pieces))


def run(out,size,preview):
    out.mkdir(parents=True,exist_ok=True)
    geometry=WhaleCube()
    faces,normal=geometry.geometry(0)
    assert np.allclose(faces.min(axis=(0,1)),-H,atol=.03)
    assert np.allclose(faces.max(axis=(0,1)),H,atol=.03)
    scene=Scene(N,faces,normal,geometry.palette,size,1,'gallery',penumbra=.27,tilt=(0.,0.))
    scene.wall=2.03*N
    scene.environment='patina'
    place(scene,(-39,10,.54,-.051,1.79,6.5))
    if preview:
        board=Image.new('RGB',(size[0]*2,2*(size[1]+24)),'#16262a')
        draw=ImageDraw.Draw(board)
        for i,(name,t,phase) in enumerate((('Opaque cube',0,None),('Leaves open',.82,None),
                                            ('Full-body flex',1,1.8),('Recovery',1,4.4))):
            view=scene.render(*geometry.geometry(t,phase))
            x,y=i%2*size[0],i//2*(size[1]+24)
            board.paste(view,(x,y+23))
            draw.text((x+8,y+4),name,fill='#f2e6cc')
        board.save(out/'four-poses.jpg',quality=94)
        return
    total=REST+OPEN+SWIM+END
    phases=[(0,None)]*REST+[(i/OPEN,None) for i in range(1,OPEN+1)]
    phases+= [(1,i/(SWIM-1)*np.pi*2) for i in range(SWIM)]+[(1,np.pi*2)]*END
    masks=[]
    report=[]
    with TemporaryDirectory(dir=out) as work:
        score=Path(work)/'score.wav'
        sound=[(REST+OPEN,261.63),(REST+OPEN+SWIM,196)]
        movement_score(score,total,sound,[OPEN,SWIM],[REST,0],[(2,0,1),(1,0,1)],'tidal')
        writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
                  '-video_size',f'{size[0]}x{size[1]}','-r',str(FPS),'-i','-','-i',str(score),
                  '-c:v','libx264','-crf','17','-c:a','aac','-pix_fmt','yuv420p','-movflags','+faststart',
                  str(out/'WHALE_CUBE.mp4')],stdin=subprocess.PIPE)
        last=None
        try:
            for i,(t,phase) in enumerate(phases):
                if (t,phase)!=last:
                    image=scene.render(*geometry.geometry(t,phase))
                last=(t,phase)
                writer.stdin.write(image.tobytes())
                masks.append(read_wall(scene))
                report.append(dict(frame=i,inside=scene.projection_in_camera(),
                                   covered=scene.occluded_wall_fraction))
                if i in (0,REST+OPEN-1,REST+OPEN+15,REST+OPEN+45,total-1):
                    image.save(out/f'frame-{i:03d}.png')
                    print(i,flush=True)
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError('Could not encode whale proof.')
        finally:
            if writer.poll() is None:
                writer.stdin.close()
                writer.wait()
    subprocess.run(['ffmpeg','-v','error','-i',str(out/'WHALE_CUBE.mp4'),'-f','null','-'],check=True)
    (out/'film.json').write_text(json.dumps(dict(frames=total,duration=total/FPS,
                 swim=[REST+OPEN,REST+OPEN+SWIM],measurement=report),indent=2),encoding='utf-8')
    np.savez_compressed(out/'wall-casts.npz',wall=np.stack(masks))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',type=int,nargs=2,default=(1280,720))
    parser.add_argument('--preview',action='store_true')
    a=parser.parse_args()
    run(a.out,tuple(a.size),a.preview)

