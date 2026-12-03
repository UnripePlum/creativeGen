"""Render the same posed mesh and two collimated light fields in one room."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage

from two_walls import PREVIOUS
from render import Scene, e04, load_model, transform
from search import layer_mask, rotate


class Corner(Scene):
    rasterize = staticmethod(e04.rasterize)
    wall_magnification = (1., 1.)
    wall_relay = (None,None)
    wall_tints = ((197.,155.,96.),(110.,167.,189.))

    def __init__(self, n, faces, normal, colors, size, angle, dark, camera_yaw, pitch, span,
                 flat_wall, haze, lens, material, distance, point_distance, windows=None, tilt=(.65,.55)):
        self.beams = (0., float(angle))
        self.dark = dark
        self.flat_wall = flat_wall
        self.haze = haze
        self.windows=windows
        self.sources=((point_distance,0.),(point_distance,0.))
        self.lamp_focus_z=0.
        self.receiver_depth = distance*n
        super().__init__(n,faces,normal,colors,size,1,'gallery',penumbra=.18,tilt=tilt,
                         point_distance=point_distance)
        self.environment = material
        self.floor = -.70*n
        self.lens_distance = lens*n
        self.ppu = self.height/(span*n)
        self.focal_x = 0.
        self.focal_z = (.32 if flat_wall else .10)*n
        self.camera_angles(camera_yaw, pitch)
        self.prepare_canvas()
        self.prepare_satin()

    def use_lamp(self,index):
        distance,focus=self.sources[index]
        self.light_distance=distance*self.n
        self.lamp_focus_z=focus*self.n

    def light_plane(self,x,z,y):
        u,v=super().light_plane(x,z-self.lamp_focus_z,y)
        return u,v+self.lamp_focus_z

    def to_wall(self,xy,index):
        relay=self.wall_relay[index]
        if relay is None:
            return xy*self.wall_magnification[index]
        matrix,shift=relay
        return xy@matrix.T+self.n*shift

    def from_wall(self,xy,index):
        relay=self.wall_relay[index]
        if relay is None:
            return xy/self.wall_magnification[index]
        matrix,shift=relay
        return (xy-self.n*shift)@np.linalg.inv(matrix).T

    def prepare_canvas(self):
        n = self.n
        h, w = self.height, self.width
        u = self.focal_x+(np.arange(w)+.5-w/2)/self.ppu
        v = self.focal_z-(np.arange(h)+.5-h/2)/self.ppu
        origin = u[None, :, None]*self.right+v[:, None, None]*self.up
        direction=np.broadcast_to(self.forward,origin.shape)
        if self.lens_distance:
            focus=self.focal_x*self.right+self.focal_z*self.up
            direction=direction+(origin-focus)/self.lens_distance
            origin=np.broadcast_to(focus-self.lens_distance*self.forward,origin.shape)
        toward=direction[...,2]<0.
        floor=np.where(toward,(self.floor-origin[...,2])/np.where(toward,direction[...,2],-1.),np.inf)
        if self.flat_wall:
            half = np.deg2rad(self.beams[-1]/2.)
            wall_normal = np.array((np.sin(half),np.cos(half),0.))
            denominator = direction@wall_normal
            if np.any(denominator<=0.):
                raise ValueError('The camera must face the illuminated wall')
            flat_depth = (self.receiver_depth-origin@wall_normal)/denominator
            flat_points = (origin+flat_depth[...,None]*direction).reshape(-1,3)
        receiver = []
        for index,yaw in enumerate(self.beams):
            self.use_lamp(index)
            local_origin = rotate(origin.reshape(-1, 3), 2, np.deg2rad(yaw)).reshape(h,w,3)
            if self.flat_wall:
                depth = flat_depth
                plane = rotate(flat_points,2,np.deg2rad(yaw)).reshape(h,w,3)
                screen = np.stack(self.light_plane(*plane[..., [0,2,1]].transpose(2,0,1)),axis=-1)
            else:
                local_direction=rotate(direction.reshape(-1,3),2,np.deg2rad(yaw)).reshape(h,w,3)
                forward=local_direction[...,1]>0.
                depth=(self.receiver_depth-local_origin[...,1])/np.where(forward,local_direction[...,1],1.)
                plane=local_origin+depth[...,None]*local_direction
                screen = np.stack(self.light_plane(*plane[..., [0,2,1]].transpose(2,0,1)), axis=-1)
                depth=np.where(forward,depth,np.inf)
            receiver.append((depth,self.from_wall(screen,index)))
        walls = np.stack([depth for depth,_ in receiver])
        self.canvas_depth = self.camera_depth(np.minimum(walls.min(axis=0),floor)-self.lens_distance)
        on_wall = walls.min(axis=0)<floor
        left = walls.argmin(axis=0)==0
        grain = np.random.default_rng(944).normal(0,.86,(h,w,1))
        center = np.exp(-.42*((u[None,:]/n)**2+(v[:,None]/n)**2))
        floor_light = np.exp(-.5*(np.maximum(floor-self.lens_distance,0)/(1.9*n))**2) * center
        wall_rgb = np.where(left[...,None],(43.,40.,36.),(34.,42.,46.))+center[...,None]*(16.,15.,14.)
        floor_rgb = np.array((32.,34.,35.))+floor_light[...,None]*(31.,23.,13.)
        self.background = np.where(on_wall[...,None],wall_rgb,floor_rgb)+grain
        self.screens = []
        for j, (_,xy) in enumerate(receiver):
            beam=self.light_window(xy,j)
            beam *= beam*(3.-2.*beam)
            visible = on_wall & (beam>0)
            if not self.flat_wall:
                visible &= left==(j==0)
            x,z = xy[visible].T
            x0,z0 = self.light_origin
            cols = np.rint((x-x0)*self.light_step).astype(int)
            rows = np.rint((z0-z)*self.light_step).astype(int)
            self.screens.append((visible,beam[visible],rows,cols))
        self.use_lamp(0)

    def light_window(self,xy,index):
        if self.windows is None:
            radius=np.linalg.norm(xy,axis=-1)/self.n
            outer=.62 if self.dark else .433
            return np.clip((outer-radius)/.036,0.,1.)
        center,extent,rectangular=self.windows[index]
        coordinate=np.abs((xy/self.n-np.asarray(center))/np.asarray(extent))
        radius=coordinate.max(axis=-1) if rectangular else np.linalg.norm(coordinate,axis=-1)
        return np.clip((1.-radius)/.055,0.,1.)

    def beam_haze(self, camera_depth, light_maps):
        """Integrate colored scatter only along rays before the nearest visible surface."""
        yy,xx=np.mgrid[1:self.height:3,1:self.width:3]
        u=self.focal_x+(xx+.5-self.width/2)/self.ppu
        v=self.focal_z-(yy+.5-self.height/2)/self.ppu
        positions=(u[...,None]*self.right+v[...,None]*self.up).reshape(-1,3)
        stop=camera_depth[yy,xx].ravel()
        direction=np.broadcast_to(self.forward,positions.shape)
        if self.lens_distance:
            focus=self.focal_x*self.right+self.focal_z*self.up
            direction=direction+(positions-focus)/self.lens_distance
        result=np.zeros((len(positions),3),np.float32)
        colors=((213.,148.,78.),(105.,169.,203.))
        x0,z0=self.light_origin
        depth_samples=np.linspace(-2.0,2.30,23)*self.n
        for index,(yaw,light,color) in enumerate(zip(self.beams,light_maps,colors)):
            self.use_lamp(index)
            angle=np.deg2rad(yaw)
            origins=rotate(positions,2,angle)
            ray=rotate(direction,2,angle)
            accumulated=np.zeros(len(positions),np.float32)
            for depth in depth_samples:
                point=origins+depth*ray
                x,y,z=point.T
                dx,dz=self.light_plane(x,z,y)
                radius=np.hypot(dx,dz)/self.n
                present=(self.camera_depth(depth)<stop)&(y>-1.57*self.n)&(y<self.receiver_depth)&(radius<.433)
                indices=np.flatnonzero(present)
                if indices.size:
                    col=np.rint((dx[indices]-x0)*self.light_step).astype(int)
                    row=np.rint((z0-dz[indices])*self.light_step).astype(int)
                    transmitted=light[row,col]>=self.optical_depth_coord(y[indices])
                    rim=np.clip((.433-radius[indices])/.07,0.,1.)
                    rise=np.clip((y[indices]/self.n+1.57)/.24,0.,1.)
                    accumulated[indices]+=transmitted*rim*rise
            result+=accumulated[:,None]*np.asarray(color)/len(depth_samples)
        self.use_lamp(0)
        canvas=Image.fromarray(np.uint8((result.reshape(*yy.shape,3)*self.haze).clip(0,255)))
        return np.asarray(canvas.resize(self.size,Image.Resampling.BILINEAR))

    def frame_coverage(self, occluded, yaw):
        x0,z0=self.light_origin
        axis=np.arange(self.light_size)/self.light_step
        x,z=np.meshgrid(x0+axis,z0-axis)
        if self.windows is None:
            on_disk=x*x+z*z<((.60 if self.dark else .417)*self.n)**2
        else:
            on_disk=self.light_window(np.stack((x,z),axis=-1),self.beams.index(yaw))>.5
        shown=(occluded if self.dark else ~occluded)&on_disk
        if not shown.any():
            return 0.
        plane=self.to_wall(np.column_stack((x[shown],z[shown])),self.beams.index(yaw))
        local=np.column_stack((plane[:,0],np.zeros(shown.sum()),plane[:,1]))
        spread=np.column_stack((np.full(len(local),self.light_slope[0]),np.ones(len(local)),
                                np.full(len(local),self.light_slope[1])))
        if self.light_distance:
            spread+=local/self.light_distance
            spread[:,2]-=self.lamp_focus_z/self.light_distance
        local_to_world=-np.deg2rad(yaw)
        points=rotate(local,2,local_to_world)
        direction=rotate(spread,2,local_to_world)
        if self.flat_wall:
            half=np.deg2rad(self.beams[-1]/2.)
            normal=np.array((np.sin(half),np.cos(half),0.))
            depth=(self.receiver_depth-points@normal)/(direction@normal)
            points+=depth[:,None]*direction
            inside=np.ones(len(points),bool)
        else:
            points+=self.receiver_depth*direction
            other=self.beams[-1] if yaw==0. else 0.
            inside=rotate(points,2,np.deg2rad(other))[:,1]<=self.receiver_depth+1.e-6
        u,v=self.view_coordinates(points)[:,:2].T+.5
        return float(np.mean(inside&(u>=0)&(u<self.width)&(v>=0)&(v<self.height)&(points[:,2]>=self.floor)))

    def wall_shadow_response(self, occluded, index):
        return ndimage.gaussian_filter(occluded.astype(np.float32),
                                       self.penumbra*self.light_step,truncate=2.5)

    def projection_tint(self,index,rows,cols):
        return np.array(self.wall_tints[index])*(.77 if self.flat_wall else 1.)

    def render(self, faces, normals, audit=True, store_light=False):
        points = faces.reshape(-1,3)
        image = self.background.copy()
        positions = self.view_coordinates(points)
        if getattr(self,"capture_bounds",False):
            xy=positions[:,:2]
            self.subject_margin=float(min(xy.min(),(np.array(self.size)-xy).min()))
        depth,ids = self.rasterize(positions,self.tri,self.width,self.height)
        body = depth < self.canvas_depth
        self.masks = []
        self.visible_projection = []
        self.projection_coverage = []
        light_maps=[]
        transport = getattr(self,"light_transport",None)
        transported=[]
        direct=np.zeros_like(image,dtype=np.float32) if store_light else None
        for j, (visible,beam,rows,cols) in enumerate(self.screens):
            self.use_lamp(j)
            local = rotate(points,2,np.deg2rad(self.beams[j]))
            space = self.light_coordinates(local)
            light,_ = self.rasterize(space,self.tri,self.light_size,self.light_size)
            light_maps.append(light)
            if j==0:
                key_depth=light
            occluded = light < self.optical_depth_coord(self.receiver_depth)
            if transport is None:
                transmitted = 1.-self.wall_shadow_response(occluded,j)
            else:
                field = transport.trace(j,light)
                transported.append(field)
                transmitted = transport.receiver(field,j)
            tint = self.projection_tint(j,rows,cols)
            radiance=(beam*transmitted[rows,cols])[:,None]*tint
            image[visible]+=radiance
            if store_light:
                direct[visible]+=radiance
            if audit:
                x = np.arange(self.n)-self.n//2
                x0,z0 = self.light_origin
                rx = np.rint((x-x0)*self.light_step).astype(int)
                rz = np.rint((z0+x)*self.light_step).astype(int)
                self.masks.append(occluded[np.ix_(rz,rx)])
                self.projection_coverage.append(self.frame_coverage(occluded,self.beams[j]))
                form = (transmitted[rows,cols]<.5 if self.dark else transmitted[rows,cols]>.5)&(beam>.5)
                self.visible_projection.append(1.-np.count_nonzero(form&body[visible])/max(1,np.count_nonzero(form)))
        self.use_lamp(0)
        if audit and getattr(self,'capture_light',False):
            self.light_rasters=light_maps
        if transport is not None:
            self.ray_traces=transported
        image[body] = self.shade_satin(normals,positions,ids,body,depth,key_depth)
        if self.haze:
            image+=self.beam_haze(np.minimum(depth,self.canvas_depth),transported if transport is not None else light_maps)
        if store_light:
            self.direct_wall=direct
            self.wall_exposed=~body
        return Image.fromarray(image.clip(0,255).astype(np.uint8))


def ease(u):
    return u*u*(3.-2.*u)


class Phosphor:
    """Fast charge and exponential discharge in the simulated receiving surface."""

    def __init__(self, seconds):
        self.memory=None
        self.decay=np.exp(-1./(24.*seconds))

    def exposure(self,image,direct,clear):
        if self.memory is None:
            self.memory=direct.copy()
        np.maximum(self.memory*self.decay,direct,out=self.memory)
        residual=(self.memory-direct)*.38
        return (np.asarray(image,dtype=np.float32)+residual*clear[...,None]).clip(0,255).astype(np.uint8).tobytes()


def run(args):
    if args.afterglow<0. or (args.afterglow and not args.movie):
        raise ValueError('Afterglow needs a positive decay time and a continuous movie')
    with np.load(args.study/'cube.npz') as source:
        points,goals,casts = (source[key] for key in ('points','goals','casts'))
    study = json.loads((args.study/'study.json').read_bytes())
    n,angle = study['n'],study['angle']
    groups = study['selected']['route']
    timing = None
    if args.timing:
        timing_data=json.loads(args.timing.read_bytes())
        timing=[np.asarray(row['selected']['angles']) for row in timing_data.get('groups',[timing_data])]
        if len(timing)!=len(groups) or any(curve.shape[1]!=len(group) for curve,group in zip(timing,groups)):
            raise ValueError('The timing record must cover the selected layers in each group')
    moves = [action for group in groups for action in group]
    stops = [0,*np.cumsum([len(group) for group in groups]).tolist()]
    args.out.mkdir(parents=True,exist_ok=True)
    shape = args.out/'mesh.npz'
    metadata = dict(n=n,moves=moves,checkpoints=stops,subjects=['pair']*len(stops))
    shape.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    np.savez_compressed(shape,points=points,targets=goals[::2],shadows=casts[::2])
    _,setup,tags,_,_ = load_model(shape,.075,tuple(args.size),1,args.smooth,'gallery',signed=True,
                                   protect_thin=True,soft_normals=True)
    pitch=args.pitch if args.pitch is not None else (39. if args.flat_wall else 8.)
    distance=args.wall if args.wall is not None else (1.47 if args.flat_wall else 1.87)
    scene = Corner(n,setup.faces,setup.normal,setup.color,tuple(args.size),angle,not study['bright'],
                   args.yaw if args.yaw is not None else angle/2.,pitch,args.span,args.flat_wall,args.haze,
                   args.lens,args.material,distance,study.get('point_distance',0.))
    faces, normals = scene.faces,scene.normal
    report = []
    encoder = None
    phosphor=Phosphor(args.afterglow) if args.afterglow else None
    if args.movie:
        encoder = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
            '-video_size',f'{scene.width}x{scene.height}','-framerate','24','-i','-',
            '-an','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',
            str(args.out/'TURN_OF_LIGHT.mp4')], stdin=subprocess.PIPE)

    def write(image, repetitions=1):
        if encoder:
            if phosphor:
                for _ in range(repetitions):
                    encoder.stdin.write(phosphor.exposure(image,scene.direct_wall,scene.wall_exposed))
            else:
                encoder.stdin.write(image.tobytes()*repetitions)

    try:
        for pose in range(len(stops)):
            still = scene.render(faces,normals,store_light=bool(phosphor))
            still.save(args.out/f'pose-{pose}.png')
            np.savez_compressed(args.out/f'wall-{pose}.npz',occlusion=np.stack(scene.masks))
            report.append(dict(pose=pose,visible=scene.visible_projection.copy(),
                               coverage=scene.projection_coverage.copy()))
            print(report[-1],flush=True)
            write(still,40 if pose in (0,len(stops)-1) else 27)
            if pose==len(groups):
                break
            group=groups[pose]
            active=[layer_mask(tags,n,axis,layer) for axis,layer,_ in group]
            if encoder:
                for sample in range(args.turn_frames):
                    current, direction = faces,normals
                    for k,((axis,_,sign),selected) in enumerate(zip(group,active)):
                        phase=(sample+1)/(args.turn_frames+1)
                        if timing is None:
                            delay=(k-(len(group)-1)/2)*.12
                            t=np.clip((phase-.08-delay)/.84,0.,1.)
                            fraction=ease(t)
                        else:
                            curve=timing[pose]
                            fraction=np.interp(phase,np.linspace(0.,1.,len(curve)),curve[:,k])
                        current,direction=transform(current,direction,selected,axis,sign*np.pi/2*fraction)
                    write(scene.render(current,direction,audit=False,store_light=bool(phosphor)))
            for (axis,_,sign),selected in zip(group,active):
                faces,normals=transform(faces,normals,selected,axis,sign*np.pi/2)
                tags[selected]=np.rint(rotate(tags[selected],axis,sign*np.pi/2)).astype(tags.dtype)
    finally:
        if encoder:
            encoder.stdin.close()
            if encoder.wait()!=0:
                raise RuntimeError('Film encoding failed')
    (args.out/'corner.json').write_text(json.dumps(dict(screens=report,dimensions=args.size,
        camera_yaw=args.yaw if args.yaw is not None else angle/2.,camera_pitch=pitch,beam_angle=angle,
        move_groups=groups,turn_frames=args.turn_frames,flat_wall=args.flat_wall,haze=args.haze,
        lens=args.lens,smooth=args.smooth,material=args.material,wall_widths=distance,
        point_distance=study.get('point_distance',0.),afterglow=args.afterglow,
        timing=args.timing.as_posix() if args.timing else None),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--size',type=int,nargs=2,default=(1000,540))
    parser.add_argument('--yaw',type=float)
    parser.add_argument('--pitch',type=float)
    parser.add_argument('--span',type=float,default=1.71)
    parser.add_argument('--turn-frames',type=int,default=40)
    parser.add_argument('--flat-wall',action='store_true')
    parser.add_argument('--haze',type=float,default=0.)
    parser.add_argument('--lens',type=float,default=0.)
    parser.add_argument('--wall',type=float)
    parser.add_argument('--smooth',type=float,default=.55)
    parser.add_argument('--material',choices=('bronze','limestone','plaster','patina','indigo'),default='bronze')
    parser.add_argument('--afterglow',type=float,default=0.)
    parser.add_argument('--timing',type=Path)
    parser.add_argument('--movie',action='store_true')
    run(parser.parse_args())
