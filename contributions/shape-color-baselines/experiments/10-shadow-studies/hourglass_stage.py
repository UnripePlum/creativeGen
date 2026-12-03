"""Show the clock and its perpendicular sand projection in one camera."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from clock_cubies import HAND_RADIUS,SIZE,dial,rotated
from clock_stage import plate_mesh
from clock_sand import HEIGHT,glass,glass_width
from corner_stage import Corner
from search import rotate


class Room(Corner):
    def light_window(self,xy,index):
        if not index:
            return super().light_window(xy,index)
        x,z=np.moveaxis(xy/self.n,-1,0)
        signed=np.minimum(HEIGHT-abs(z),glass_width(z)-abs(x))
        return np.clip((signed+.001)/.004,0.,1.)

    def prepare_canvas(self):
        super().prepare_canvas()
        x0,z0=self.light_origin
        dial_cells,_,dial_rows,dial_cols=self.screens[0]
        dx=(x0+dial_cols/self.light_step)/self.n
        dz=(z0-dial_rows/self.light_step)/self.n
        radius=np.hypot(dx,dz)
        phase=np.arctan2(dx,dz)*6/np.pi
        tick=((abs(phase-np.rint(phase))<.042)&(radius>.394)&(radius<.423))
        self.background[dial_cells]+=tick[:,None]*np.array((35.,29.,21.))
        cells,_,rows,cols=self.screens[1]
        x=(x0+cols/self.light_step)/self.n
        z=(z0-rows/self.light_step)/self.n
        # A pale outline etched in the receiver marks the two glass chambers
        # even when the sand shadow reaches an edge of the lamp aperture.
        inner=np.minimum(HEIGHT-abs(z),glass_width(z)-abs(x))
        edge=np.clip((.010-inner)/.009,0.,1.)
        self.background[cells]+=edge[:,None]*np.array((31.,51.,55.))


def clock_timing(clock):
    centers,_,_,_=dial(1.75,37,True)
    fixed,front,middle=clock
    glyphs=np.asarray(fixed)>0
    y,x=np.ogrid[:SIZE,:SIZE]
    visible=np.flatnonzero((x-SIZE//2)**2+(y-SIZE//2)**2>(HAND_RADIUS+1)**2)
    regions=[((x-u)**2+(y-v)**2<=37**2).ravel()[visible] for u,v in centers]
    for i in (2,3):
        regions[i][:]=False
    foreign=glyphs.ravel()[visible]&np.logical_or.reduce(regions)
    offsets=visible[foreign]
    values=np.linspace(0.,1.,65)
    front_rays=np.stack([rotated(front,t).ravel()[offsets] for t in values])
    middle_rays=np.stack([rotated(middle,-2.-t).ravel()[offsets] for t in values])
    leaks=(front_rays.astype(np.float32)@middle_rays.astype(np.float32).T).astype(int)
    previous={}
    scores={(0,0):(int(leaks[0,0]),int(leaks[0,0]))}
    for i,j in np.ndindex(leaks.shape):
        if not (i or j):
            continue
        options=((i-1,j-1),(i-1,j),(i,j-1))
        best=min((max(scores[p][0],int(leaks[i,j])),
                  scores[p][1]+int(leaks[i,j]),order,p)
                 for order,p in enumerate(options) if p in scores)
        scores[i,j]=best[:2]
        previous[i,j]=best[3]
    state=(len(values)-1,len(values)-1)
    best_peak=scores[state][0]
    path=[state]
    while path[-1]!=(0,0):
        path.append(previous[path[-1]])
    turns=values[np.asarray(path[::-1])]
    slots=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(turns,axis=0),axis=1))]
    slots/=slots[-1]
    return slots,turns,dict(max_foreign_pixels=best_peak,
                            synchronized_foreign_pixels=int(leaks.diagonal().max()))


def sculpture(data, clock=None):
    if clock is None:
        _,fixed,front,middle=dial(1.75,37,True)
    else:
        fixed,front,middle=clock
    width=48
    # Keep cap geometry precisely equal to the original clock masks.
    new=[]
    low,high=-width/6+.46,width/6-.46
    new.append(plate_mesh(front,width,-width/2+.46,-width/6-.46))
    new.append(plate_mesh(fixed,width,width/6+.46,width/2-.46))
    sand,ys=data['volume'],data['centers']
    neighbors=(ys[1:]+ys[:-1])*width/2
    bounds=np.r_[low,neighbors,high]
    middle_pieces=[]
    for i,cut in enumerate(sand):
        if i in (0,len(sand)-1):
            middle_pieces.append(plate_mesh(middle,width,bounds[i],bounds[i+1]))
        else:
            adjacent=(sand[i-1] if i>1 else False,sand[i+1] if i<len(sand)-2 else False)
            middle_pieces.append(plate_mesh(~cut,width,bounds[i],bounds[i+1],neighbors=adjacent))
    new.insert(1,tuple(np.concatenate(parts) for parts in zip(*middle_pieces)))
    mesh,normals=(np.concatenate(parts) for parts in zip(*new))
    colors=np.concatenate([np.full(len(part[0]),i) for i,part in enumerate(new)])
    return mesh,normals,colors,(fixed,front,middle)


def run(args):
    args.output.mkdir(parents=True,exist_ok=True)
    with np.load(args.asset) as data:
        faces,normals,tags,clock=sculpture(data)
        lit=bool(data['lit']) if 'lit' in data else False
    room=Room(48,faces,normals,tags,tuple(args.size),90.,False,46.,10.,2.03,
              False,0.,0.,'limestone',args.wall_distance,0.,
              windows=(( (0.,0.),(.437,.437),False),((0.,0.),(.15,.34),True)),
              tilt=(0.,0.))
    room.penumbra=.068
    room.capture_light=True
    scene_clock,front,middle=clock
    slots,turns,timing=clock_timing(clock)
    x0,z0=room.light_origin
    centered=(np.arange(SIZE)+.5-SIZE/2)*room.n/SIZE
    rows=np.rint((z0+centered)*room.light_step).astype(int)
    cols=np.rint((centered-x0)*room.light_step).astype(int)
    z=-(np.arange(room.light_size)/room.light_step-z0)/room.n
    x=(x0+np.arange(room.light_size)/room.light_step)/room.n
    gate=glass(x[None,:],z[:,None])
    front_window=x[None,:]**2+z[:,None]**2<.42**2
    history=[]

    def show(transition,details=False):
        moved,directions=faces.copy(),normals.copy()
        front_turn=np.interp(transition,slots,turns[:,0])
        middle_turn=np.interp(transition,slots,turns[:,1])
        for part,b in enumerate((front_turn,-2.-middle_turn)):
            selected=tags==part
            theta=b*np.pi/2
            moved[selected]=rotate(faces[selected].reshape(-1,3),1,theta).reshape(-1,4,3)
            directions[selected]=rotate(normals[selected],1,theta)
        xy=room.view_coordinates(moved.reshape(-1,3))[:,:2]
        margin=float(np.min(np.r_[xy.min(axis=0),np.asarray(args.size)-xy.max(axis=0)]))
        picture=room.render(moved,directions,audit=details)
        row=dict(progress=float(transition),body_margin=margin)
        if details:
            front_light,side=room.light_rasters
            sand=(side<room.receiver_depth)^lit
            upper=int((sand&gate&(z[:,None]>0)).sum())
            lower=int((sand&gate&(z[:,None]<0)).sum())
            row.update(upper=upper,lower=lower,visibility=room.visible_projection.copy(),
                       coverage=room.projection_coverage.copy())
            if transition in (0.,1.):
                actual=(front_light>=room.receiver_depth)&front_window
                observed=actual[np.ix_(rows,cols)]
                expected=(np.asarray(scene_clock)>0)&rotated(front,transition)&rotated(middle,-2.-transition)
                row['clock_overlap']=float((observed&expected).sum()/(observed|expected).sum())
        history.append(row)
        return picture

    poses=[0.,.25,.5,.75,1.]
    images=[show(t,details=True) for t in poses]
    for i,photo in enumerate(images):
        photo.save(args.output/f'pose-{i}.png')
    canvas=Image.new('RGB',(1440,810),'#1c2427')
    for i,photo in enumerate(images[j] for j in (0,2,3,4)):
        canvas.paste(photo.resize((720,405),Image.Resampling.LANCZOS),((i%2)*720,(i//2)*405))
    canvas.save(args.output/'three-to-four.jpg',quality=94)
    stills=history.copy()
    first,finish=stills[0],stills[-1]
    if not (first['upper']>finish['upper'] and first['lower']<finish['lower']):
        raise RuntimeError('Sand did not transfer to the lower chamber')
    assert min(first['clock_overlap'],finish['clock_overlap'])>.90
    assert min(min(row['coverage']+row['visibility']) for row in stills)>.96
    assert min(row['body_margin'] for row in stills)>5
    frames=0
    if args.movie:
        destination=args.output/'clock-sand.mp4'
        encoder=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-video_size',f'{args.size[0]}x{args.size[1]}','-framerate','24','-i','-','-an',
            '-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)],stdin=subprocess.PIPE)
        try:
            encoder.stdin.write(images[0].tobytes()*36)
            for i in range(1,61):
                t=i/61
                phase=t*t*(3-2*t)
                encoder.stdin.write(show(phase).tobytes())
            encoder.stdin.write(images[-1].tobytes()*36)
            frames=132
        finally:
            encoder.stdin.close()
            if encoder.wait()!=0:
                raise RuntimeError('The movie encoder failed')
        subprocess.run(['ffmpeg','-v','error','-i',str(destination),'-f','null','-'],check=True)
    assert min(row['body_margin'] for row in history)>5
    (args.output/'verification.json').write_text(json.dumps(dict(stills=stills,frames=frames,
        min_cube_margin=min(row['body_margin'] for row in history),asset=args.asset.name,
        timing=timing,lit_sand=lit),indent=2),encoding='utf-8')
    print(stills,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--size',type=int,nargs=2,default=(1120,630))
    parser.add_argument('--movie',action='store_true')
    parser.add_argument('--wall-distance',type=float,default=1.94)
    run(parser.parse_args())
