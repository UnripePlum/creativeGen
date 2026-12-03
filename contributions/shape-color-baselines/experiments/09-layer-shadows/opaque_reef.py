"""An opaque folding cube whose own plates cast full-body marine motion."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from cinematic_take import ease, place
from readable_reef import masks
from render import FPS, Scene, movement_score
from search import rotate


N = 69
THICK = .026
PITCH = .996
SIDES = np.array(((0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)))
CORNERS = np.array(((-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),
                    (1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)),dtype=np.float32)
NORMALS = np.array(((-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)),dtype=np.float32)
LAYOUT = (14,30,54,27,57,28,62,20)


def signed_fields():
    return np.stack([ndimage.distance_transform_edt(m)-ndimage.distance_transform_edt(~m) for m in masks(N)])


def contour(fields, subject, phase):
    v,u = np.indices((N,N),dtype=np.float32)
    s = np.sin(phase)
    if subject == 0:
        # The hull heaves and pitches with the sails, which lag behind its roll.
        dx,dy = u-34,v-44
        angle = .14*s
        x = np.cos(angle)*dx+np.sin(angle)*dy+34-1.55*s
        y = -np.sin(angle)*dx+np.cos(angle)*dy+44-2.35*np.sin(phase-.33)
        x -= np.clip((43-v)/31.,0,1)**1.4*3.8*np.sin(phase+.73)
    elif subject == 1:
        # The leading crest advances, then curls down while its base keeps flowing.
        crest = np.exp(-((u-37)/29.)**2-((v-25)/15.)**2)
        base = np.exp(-((v-49)/10.)**2)
        x = u-3.0*s-3.4*crest*np.sin(phase-.36)-1.8*base*np.sin(phase+u*.047)
        y = v-3.0*crest*np.cos(phase)-1.65*base*np.sin(phase-.26)
    else:
        # Body flex travels from the shoulder toward the tail during each stroke.
        dx,dy = u-36,v-28
        angle=.085*np.sin(phase-.65)
        extent=np.clip((u-11)/53,0,1)
        x=np.cos(angle)*dx+np.sin(angle)*dy+36-2.45*s
        y=-np.sin(angle)*dx+np.cos(angle)*dy+28-2.15*np.sin(phase-.45)
        y-=(1.2+6.8*extent**1.7)*np.sin(phase-2.4*extent)
    signed=ndimage.map_coordinates(fields[subject],(y,x),order=1,mode='constant',cval=-10)
    return np.clip(.50+signed*.73,0.,1.)


class FoldedCube:
    def __init__(self):
        z,x=np.indices((N,N),dtype=np.float32)-(N-1)*.5
        self.grid=np.stack((x.ravel(),np.zeros(N*N,dtype=np.float32),-z.ravel()),axis=1)
        self.outer=CORNERS*np.array((PITCH,THICK,PITCH),dtype=np.float32)*.5
        groups=(np.arange(N)//23)
        large=(groups[:,None]+groups[None,:])%3
        # Separate the materials into large face groups with matching physical seams.
        self.palette=np.concatenate((large.ravel().repeat(6),
                    ((large.ravel()+1)%3).repeat(6),np.array([0,0,0,0,2,2,2,2]).repeat(6)))

    @staticmethod
    def rim(openness):
        faces,normals=[],[]
        corners = ((0,-1,-1),(0,1,1),(2,-1,1),(2,1,-1))
        for axis,sign,edge in corners:
            across=2-axis
            width=np.array([N/2,N-1.18,N/2],dtype=np.float32)
            width[axis]=THICK*.3
            pivot=np.zeros(3,dtype=np.float32)
            pivot[axis]=sign*(N-width[axis])/2
            pivot[across]=edge*N/2
            extension=np.zeros(3,dtype=np.float32)
            extension[across]=-edge*N/2
            rim_fold=openness*.70
            for angle in (rim_fold,-rim_fold):
                segment=CORNERS*width*.5+extension*.5
                box=rotate(segment,1,angle)+pivot
                faces.append(box[SIDES])
                normals.append(rotate(NORMALS,1,angle))
                pivot=pivot+rotate(extension[None],1,angle)[0]
        return np.concatenate(faces), np.concatenate(normals)

    def plane(self, rotation, depth, aperture, shutter=0.):
        # A closed plate is perpendicular to the fixed light. Open plates present their edge.
        lift=1-aperture.ravel()
        a=np.arccos(np.clip(lift,0,1))
        a=np.minimum(np.pi/2,np.maximum(0,a+shutter))
        c,s=np.cos(a)[:,None],np.sin(a)[:,None]
        local=np.broadcast_to(self.outer[None],(N*N,8,3)).copy()
        local[:,:,1]=self.outer[:,1]*c-self.outer[:,2]*s
        local[:,:,2]=self.outer[:,1]*s+self.outer[:,2]*c
        n=np.broadcast_to(NORMALS[None],(N*N,6,3)).copy()
        n[:,:,1]=NORMALS[:,1]*c-NORMALS[:,2]*s
        n[:,:,2]=NORMALS[:,1]*s+NORMALS[:,2]*c
        local+=self.grid[:,None,:]
        local=rotate(local.reshape(-1,3),1,rotation).reshape(-1,8,3)
        local[:,:,1]+=depth
        return local[:,SIDES].reshape(-1,4,3),rotate(n.reshape(-1,3),1,rotation)

    def geometry(self, rotations, coverage):
        fs,ns=[],[]
        openness=min(1.,max(np.abs(rotations))/(np.pi/2))
        surround,surround_normals=self.rim(openness)
        for turn,mask,side in zip(rotations,coverage,(-1,1)):
            f,n=self.plane(turn,side*((N-THICK)/2+4*openness),1-mask)
            fs.append(f)
            ns.append(n)
        return np.concatenate((*fs,surround)),np.concatenate((*ns,surround_normals))


def slot_mask(mask, count):
    # At the cardinal poses sample the desired image in each rotating plate bank's coordinates.
    return np.rot90(mask,count)


def layered_masks(target,subject,turns):
    y,x=np.indices(target.shape)
    if subject==0:
        front=y<44
        back=y>=42
    elif subject==1:
        front=y<38+(x-35)*.16
        back=y>=35+(x-35)*.16
    else:
        front=x<43+(y-28)*.16
        back=x>=40+(y-28)*.16
    return tuple(slot_mask(target*region,turn) for region,turn in zip((front,back),turns))


def sequence(fields):
    minute=np.pi*2
    even=np.empty((N,N),dtype=np.float32)
    even.fill(1.)
    untouched=(even,even)
    for _ in range(LAYOUT[0]):
        yield 'cube',(0.,0.),untouched,even
    boat=contour(fields,0,0.)
    boat_layers=layered_masks(boat,0,(1,-1))
    xx=np.indices((N,N),dtype=np.float32)[1]/(N-1)
    for f in range(LAYOUT[1]):
        t=(f+1)/LAYOUT[1]
        e=ease(t)
        open_weight=ease(np.clip((t-xx*.28)/.72,0,1))
        front=1-open_weight+open_weight*boat_layers[0]
        exit_gate=ease(np.clip(t/.87,0,1))
        back=1-exit_gate+exit_gate*boat_layers[1]
        yield 'opening',(e*np.pi/2,-e*np.pi/2),(front,back),None
    front,back=1,-1
    for subject in range(3):
        cycle=LAYOUT[2+subject*2]
        for i in range(cycle):
            phase=minute*i/(cycle-1)
            target=contour(fields,subject,phase)
            maps=layered_masks(target,subject,(front,back))
            yield ('boat','wave','whale')[subject],(front*np.pi/2,back*np.pi/2),maps,target
        if subject==2:
            break
        following=layered_masks(contour(fields,subject+1,0.),subject+1,(front+1,back-1))
        current=layered_masks(contour(fields,subject,minute),subject,(front,back))
        for i in range(LAYOUT[3+subject*2]):
            t=(i+1)/LAYOUT[3+subject*2]
            retreat=1-ease(np.clip((t-.12)/.73,0,1))
            arrive=ease(np.clip((t-.22)/.78,0,1))
            a=ease(t)
            maps=tuple(np.maximum(past*retreat,new*arrive) for past,new in zip(current,following))
            yield 'rearrange',((front+a)*np.pi/2,(back-a)*np.pi/2),maps,None
        front,back=front+1,back-1
    last=contour(fields,2,0.)
    for _ in range(LAYOUT[-1]):
        yield 'end',(front*np.pi/2,back*np.pi/2),layered_masks(last,2,(front,back)),last


def read_wall(scene):
    n=scene.n
    points=((np.arange(n)-n//2)-scene.light_origin[0])*scene.light_step
    rows=np.rint((scene.light_origin[1]+np.arange(n)-n//2)*scene.light_step).astype(int)
    return scene.shadow[np.ix_(rows,np.rint(points).astype(int))]


def grade(shadow, expected):
    if expected is None:
        return None
    desired=expected>=.50
    return float(np.count_nonzero(desired&shadow)/max(1,np.count_nonzero(desired|shadow)))


def render(out,size,still=False):
    out.mkdir(parents=True,exist_ok=True)
    fields=signed_fields()
    cube=FoldedCube()
    faces,normals=cube.geometry((0,0),(np.ones((N,N)),)*2)
    scene=Scene(N,faces,normals,cube.palette,size,1,'gallery',penumbra=.22,tilt=(0.,0.))
    scene.wall=1.80*N
    scene.environment='patina'
    place(scene,(-43,14,.43,-.02,1.98,6.))
    start=np.ones((N,N))
    if still:
        picks=(
            ('Packed opaque plates',(0.,0.),(start,start),start),
            ('Boat',(np.pi/2,-np.pi/2),layered_masks(contour(fields,0,0),0,(1,-1)),contour(fields,0,0)),
            ('Moving wave',(np.pi,-np.pi),layered_masks(contour(fields,1,1.3),1,(2,-2)),contour(fields,1,1.3)),
            ('Bending whale',(1.5*np.pi,-1.5*np.pi),layered_masks(contour(fields,2,1.3),2,(3,-3)),contour(fields,2,1.3)))
        board=Image.new('RGB',(size[0]*2,(size[1]+24)*2),'#17262d')
        draw=ImageDraw.Draw(board)
        for i,(label,angles,cover,expected) in enumerate(picks):
            pos,normal=cube.geometry(angles,cover)
            image=scene.render(pos,normal)
            x,y=(i%2)*size[0],(i//2)*(size[1]+24)
            board.paste(image,(x,y+23))
            draw.text((x+8,y+4),label,fill='#eee0c6')
            print(label,grade(read_wall(scene),expected),scene.projection_in_camera(),flush=True)
        board.save(out/'physical-preview.jpg',quality=94)
        return
    total=sum(LAYOUT)
    captured=0
    marks=[]
    order=[]
    wall_frames=[]
    recorded=None
    with TemporaryDirectory(dir=out) as work:
        audio=Path(work)/'score.wav'
        turns=[(1,-1,1),(1,0,-1),(1,1,1)]
        rests=[LAYOUT[0],LAYOUT[2],LAYOUT[4]]
        motion=[LAYOUT[1],LAYOUT[3],LAYOUT[5]]
        moments=np.cumsum(np.array(rests)+np.array(motion))
        movement_score(audio,total,list(zip(moments,[196,260,392])),motion,rests,turns,'tidal')
        encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
                '-video_size',f'{size[0]}x{size[1]}','-framerate',str(FPS),'-i','-','-i',str(audio),
                '-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',
                str(out/'OPAQUE_REEF.mp4')],stdin=subprocess.PIPE)
        try:
            for i,(chapter,rotations,cover,desired) in enumerate(sequence(fields)):
                if chapter not in ('cube','end') or chapter!=recorded:
                    pos,normals=cube.geometry(rotations,cover)
                    view=scene.render(pos,normals)
                if chapter!=recorded:
                    order.append(dict(chapter=chapter,first=i))
                    view.save(out/f'chapter-{i:03d}.png')
                    print(i,chapter,flush=True)
                recorded=chapter
                wall=read_wall(scene)
                wall_frames.append(wall)
                marks.append(dict(frame=i,chapter=chapter,iou=grade(wall,desired),
                                  wall_fraction=scene.projection_in_camera(),
                                  opaque_overlap=scene.occluded_wall_fraction))
                encoder.stdin.write(view.tobytes())
                captured+=1
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError('Could not encode the folding cube.')
        finally:
            if encoder.poll() is None:
                encoder.stdin.close()
                encoder.wait()
    if captured!=total:
        raise RuntimeError('Frame count disagrees with the choreography.')
    subprocess.run(['ffmpeg','-v','error','-i',str(out/'OPAQUE_REEF.mp4'),'-f','null','-'],check=True)
    np.savez_compressed(out/'wall-shadows.npz',wall=np.asarray(wall_frames))
    (out/'physical-film.json').write_text(json.dumps(dict(frames=captured,duration=captured/FPS,
                        plates_per_bank=N*N,banks=2,face_shell_is_opaque=True,
                        sequence=order,measurement=marks),indent=2),encoding='utf-8')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',type=int,nargs=2,default=(1280,720))
    parser.add_argument('--still',action='store_true')
    args=parser.parse_args()
    render(args.out,tuple(args.size),args.still)

