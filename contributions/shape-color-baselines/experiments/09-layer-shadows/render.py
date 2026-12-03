"""Render separated sculpture fragments and their wall occlusion in one camera."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np
from PIL import Image
from scipy import ndimage, signal as dsp

from search import ROOT, OUT, layer_mask, rotate

E04 = ROOT / "experiments/04-final-render/render.py"
spec = importlib.util.spec_from_file_location("e04_rasterizer", E04)
e04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e04)

FPS = 24
SIZE = (1280,720)
PALETTE = np.array([[107,162,151],[189,123,80],[207,201,177]], dtype=float)
BEAM_STYLES = ("beam", "paper", "glass", "absorption", "window", "gallery", "iris")


def surface(points, n, clearance):
    """Triangulate only exposed faces, including the mechanically separate seams."""
    half = n//2
    slot = n//3
    voxels = points + half
    block_ids = voxels//slot
    center = (block_ids-1)*slot
    occupancy = np.zeros((n+2,)*3, dtype=bool)
    occupancy[tuple((voxels+1).T)] = True
    faces, normals, colors, tags = [], [], [], []
    for axis in range(3):
        a,b = (axis+1)%3,(axis+2)%3
        for sign in (-1,1):
            adjacent = voxels+1
            adjacent[:,axis] += sign
            edge = (voxels[:,axis]%slot == (slot-1 if sign>0 else 0))
            expose = edge | ~occupancy[tuple(adjacent.T)]
            offsets = np.zeros((4,3),dtype=np.float32)
            offsets[:,axis] = .5*sign
            offsets[:,a], offsets[:,b] = np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]]).T
            faces.append(center[expose,None,:]+(points[expose,None,:]-center[expose,None,:]+offsets)
                         *(1-clearance/slot))
            normal = np.zeros(3)
            normal[axis] = sign
            normals.append(np.repeat(normal[None],expose.sum(),axis=0))
            colors.append(block_ids[expose,1])
            tags.append(center[expose])
    return np.concatenate(faces),np.concatenate(normals),np.concatenate(colors),np.concatenate(tags)


class Scene:
    def __init__(self,n,faces,normal,color,size,samples,style,penumbra=.25,tilt=(0.,0.),tight=False,
                 projector=False,point_distance=0.,source_radius=0.):
        self.n = n
        self.faces = faces
        self.normal = normal
        self.color = color
        self.size = size
        self.samples = samples
        self.style = style
        self.projector = projector
        self.pigments = None
        self.colored_shadow = False
        self.prism_degrees = 0.
        self.prism_spectrum = False
        self.translucent_body = False
        self.satin_vertices = None
        self.clay_texture = None
        self.cavity_model = None
        self.cavity_visibility = None
        self.environment = None
        self.key_window = None
        self.key_disk = None
        self.muted_body = False
        self.penumbra = penumbra
        self.lens_distance = 0.
        self.light_slope = np.tan(np.deg2rad(tilt))
        self.light_distance = point_distance*n
        self.source_radius = source_radius
        if point_distance and (point_distance < 2 or projector or style in ("absorption","window")):
            raise ValueError("Point-light studies require at least two sculpture widths and the beam or opaque stage")
        if source_radius<0 or (source_radius and (not point_distance or style in ("glass","absorption","window"))):
            raise ValueError("Use a non-negative finite source radius with an opaque point-light stage")
        self.light_vector = np.array([-self.light_slope[0],-1.,-self.light_slope[1]])
        self.light_vector /= np.linalg.norm(self.light_vector)
        self.wall = 2.30*n
        self.wall_fold = 0.
        self.wall_fold_center = 0.
        self.floor = -.81*n
        self.width,self.height = (x*samples for x in size)
        self.focal_x,self.focal_z = .61*n,-.02*n
        if style in ("window","iris"):
            self.focal_z = .055*n
        self.ppu = self.height/(1.74*n)
        if tight:
            self.wall = 1.94*n
            self.focal_x,self.focal_z = .51*n,-.01*n
            self.ppu = self.height/(1.63*n)
        if projector:
            self.focal_x,self.focal_z = .15*n,-.04*n
            self.ppu = self.height/(2.18*n)
        if self.light_distance:
            self.ppu *= .83
            self.focal_z += .035*n
        self.light_step = 10 if n <= 51 else 8
        self.light_origin = (-.86*n,.86*n)
        self.light_size = round(1.72*n*self.light_step)+1
        self.camera_angles(*((-36,8) if style in BEAM_STYLES else (-32,5.5)))
        if max(np.abs(tilt))>=5:
            wall_shift = self.wall*np.array([self.light_slope[0],0,self.light_slope[1]])
            self.focal_x += .48*(wall_shift@self.right)
            self.focal_z += .49*(wall_shift@self.up)
            self.ppu *= 1-.24*np.linalg.norm(self.light_slope)
        face_ids = np.arange(len(faces)*4,dtype=np.int32).reshape(-1,4)
        self.tri = face_ids[:,[0,1,2,0,2,3]].reshape(-1,3)
        self.prepare_canvas()

    def camera_angles(self,azimuth,elevation):
        azimuth,elevation = np.deg2rad((azimuth,elevation))
        self.right = np.array([np.cos(azimuth),-np.sin(azimuth),0])
        self.forward = np.array([np.sin(azimuth)*np.cos(elevation),
                                 np.cos(azimuth)*np.cos(elevation),-np.sin(elevation)])
        self.up = np.cross(self.right,self.forward)
        self.basis = np.stack((self.right,self.up,self.forward),axis=1)

    def light_plane(self,x,z,y):
        """Return where a light ray crosses the sculpture's central plane."""
        x,z = x-y*self.light_slope[0],z-y*self.light_slope[1]
        if self.light_distance:
            scale = self.light_distance/(self.light_distance+y)
            x,z = x*scale,z*scale
        return x,z

    def optical_depth_coord(self,y):
        # This monotonic reciprocal coordinate interpolates in projected pixels.
        return y if not self.light_distance else y*self.light_distance/(self.light_distance+y)

    def light_coordinates(self,positions):
        x0,z0 = self.light_origin
        x,z = self.light_plane(*positions[:,[0,2,1]].T)
        return np.stack(((x-x0)*self.light_step,(z0-z)*self.light_step,
                         self.optical_depth_coord(positions[:,1])),axis=1)

    def finite_source_shadow(self,lightspace,positions):
        """Integrate the occlusion seen from 13 positions on one emitting disc."""
        count = 13
        theta = np.arange(count)*(np.pi*(3-np.sqrt(5)))
        spread = np.sqrt((np.arange(count)+.5)/count)*self.source_radius*self.light_step
        sensor = self.wall/(self.light_distance+self.wall)
        perspective = positions[:,1]/(self.light_distance+positions[:,1])
        threshold = self.optical_depth_coord(self.wall)
        sample = np.zeros(len(self.rows),dtype=np.float32)
        domain = np.arange(self.n)-self.n//2
        x0,z0 = self.light_origin
        model_columns = (domain-x0)*self.light_step
        model_rows = (z0+domain)*self.light_step
        fine = np.zeros((self.n,self.n),dtype=np.float32)
        for dx,dz in zip(spread*np.cos(theta),spread*np.sin(theta)):
            coordinates = lightspace.copy()
            coordinates[:,0] += dx*perspective
            coordinates[:,1] -= dz*perspective
            block,_ = e04.rasterize(coordinates,self.tri,self.light_size,self.light_size)
            horizontal = np.rint(self.cols+dx*sensor).astype(int).clip(0,self.light_size-1)
            vertical = np.rint(self.rows-dz*sensor).astype(int).clip(0,self.light_size-1)
            sample += block[vertical,horizontal]<threshold
            chosen_columns = np.rint(model_columns+dx*sensor).astype(int)
            chosen_rows = np.rint(model_rows-dz*sensor).astype(int)
            fine += block[np.ix_(chosen_rows,chosen_columns)]<threshold
        self.finite_shadow = fine/count
        return sample[:,None]/count

    def view_coordinates(self,positions):
        coordinates = positions@self.basis
        if self.lens_distance:
            factor = self.lens_distance/(self.lens_distance+coordinates[:,2])
            coordinates[:,0] = self.focal_x+(coordinates[:,0]-self.focal_x)*factor
            coordinates[:,1] = self.focal_z+(coordinates[:,1]-self.focal_z)*factor
            coordinates[:,2] *= factor
        coordinates[:,0] = (coordinates[:,0]-self.focal_x)*self.ppu+self.width/2-.5
        coordinates[:,1] = (self.focal_z-coordinates[:,1])*self.ppu+self.height/2-.5
        return coordinates

    def camera_depth(self,depth):
        if self.lens_distance:
            return self.lens_distance*(1-self.lens_distance/(self.lens_distance+depth))
        return depth

    def world_at_pixels(self,x,y,depth):
        u = self.focal_x+(x+.5-self.width/2)/self.ppu
        v = self.focal_z-(y+.5-self.height/2)/self.ppu
        if self.lens_distance:
            factor = 1-depth/self.lens_distance
            u = self.focal_x+(u-self.focal_x)/factor
            v = self.focal_z+(v-self.focal_z)/factor
            depth = depth/factor
        return u[:,None]*self.right+v[:,None]*self.up+depth[:,None]*self.forward

    def raster_subset(self,positions,ids,width,height):
        depth,local = e04.rasterize(positions,self.tri[ids],width,height)
        index = np.where(np.isfinite(depth),ids[np.minimum(local,len(ids)-1)],len(self.tri))
        return depth,index

    def fixed_piece_buffers(self,faces,moving):
        if self.style in ("glass","absorption","window") or moving.all() or not moving.any():
            return None
        active = np.repeat(moving,2)
        fixed = np.flatnonzero(~active)
        positions = faces.reshape(-1,3)
        light = self.raster_subset(self.light_coordinates(positions),fixed,self.light_size,self.light_size)
        view = self.raster_subset(self.view_coordinates(positions),fixed,self.width,self.height)
        return np.flatnonzero(active),light,view

    def raster_with_fixed(self,positions,moving,fixed,width,height):
        moving_depth,moving_triangle = self.raster_subset(positions,moving,width,height)
        fixed_depth,fixed_triangle = fixed
        nearer = (moving_depth<fixed_depth)|((moving_depth==fixed_depth)&(moving_triangle<fixed_triangle))
        return np.where(nearer,moving_depth,fixed_depth),np.where(nearer,moving_triangle,fixed_triangle)

    def folded_depth(self,x,y,dx,dy):
        first=np.full(np.broadcast_shapes(np.shape(x),np.shape(y),np.shape(dx),np.shape(dy)),np.inf)
        for side in (-1,1):
            slope=self.wall_fold*side
            denominator=dy-slope*dx
            face=(self.wall-y+slope*(x-self.wall_fold_center))/np.where(abs(denominator)>1.e-9,denominator,1.)
            hit=x+face*dx
            valid=(abs(denominator)>1.e-9)&(face>0)&(side*(hit-self.wall_fold_center)>=-1.e-8)
            first=np.minimum(first,np.where(valid,face,np.inf))
        return first

    def prepare_canvas(self):
        w,h = self.width,self.height
        u = self.focal_x+(np.arange(w)+.5-w/2)/self.ppu
        v = self.focal_z-(np.arange(h)+.5-h/2)/self.ppu
        x0 = u[None,:,None]*self.right+v[:,None,None]*self.up
        rays = self.forward
        if self.lens_distance:
            if self.projector or self.style in ('chamber','kiln'):
                raise ValueError('Perspective framing is available for wall-only stages.')
            center = self.focal_x*self.right+self.focal_z*self.up
            rays = self.forward+(x0-center)/self.lens_distance
            x0 = (center-self.lens_distance*self.forward)[None,None,:]
            if np.any(rays[...,1]<=0):
                raise ValueError('Perspective framing needs the wall in front of the full camera field.')
        if self.wall_fold:
            depth_wall=self.folded_depth(x0[:,:,0],x0[:,:,1],rays[...,0],rays[...,1])
        else:
            depth_wall = (self.wall-x0[:,:,1])/rays[...,1]
        toward_floor = rays[...,2]<0
        depth_floor = (self.floor-x0[:,:,2])/np.where(toward_floor,rays[...,2],-1.)
        depth_floor = np.where(toward_floor,depth_floor,np.inf)
        wall = (depth_wall <= depth_floor)&np.isfinite(depth_wall) if self.wall_fold else depth_wall <= depth_floor
        self.canvas_depth = self.camera_depth(np.minimum(depth_wall,depth_floor)-self.lens_distance)
        if self.wall_fold:
            reached=np.where(np.isfinite(depth_wall),depth_wall,0.)
            face_x=x0[:,:,0]+reached*rays[...,0]
            face_z=x0[:,:,2]+reached*rays[...,2]
            face_y=x0[:,:,1]+reached*rays[...,1]
            wall_x,wall_z=self.light_plane(face_x,face_z,face_y)
        else:
            wall_x = x0[:,:,0]+depth_wall*rays[...,0]
            wall_z = x0[:,:,2]+depth_wall*rays[...,2]
            wall_x,wall_z = self.light_plane(wall_x,wall_z,self.wall)
        origin_x,origin_z = self.light_origin
        columns = np.rint((wall_x-origin_x)*self.light_step).astype(int)
        rows = np.rint((origin_z-wall_z)*self.light_step).astype(int)
        inside = (rows>=0)&(rows<self.light_size)&(columns>=0)&(columns<self.light_size)
        self.receives_shadow = wall & inside
        self.rows = rows[self.receives_shadow]
        self.cols = columns[self.receives_shadow]

        lamp = np.exp(-.62*((wall_x/(.86*self.n))**2+
                                  ((wall_z-.12*self.n)/(.96*self.n))**2))
        side = np.exp(-(((u[None,:]-.07*self.n)/(.85*self.n))**2+
                        (v[:,None]/(1.3*self.n))**2))
        floor_depth = np.exp(-.5*(np.maximum(depth_floor,0)/self.n)**2)
        grain = np.random.default_rng(97).normal(0,.9,(h,w))
        wall_rgb = np.array([44,58,62])+lamp[...,None]*[161,132,96]+side[...,None]*[30,24,17]
        floor_rgb = np.array([29,39,42])+floor_depth[...,None]*[57,53,48]+side[...,None]*[17,15,12]
        self.background = (np.where(wall[...,None],wall_rgb,floor_rgb)+grain[...,None]).clip(0,255).astype(np.uint8)
        self.ambient = (np.array([30,41,47])+.12*(wall_rgb-[30,41,47])+grain[...,None]).clip(0,255).astype(np.uint8)
        if self.style in ("chamber","kiln"):
            self.stage(x0,depth_floor,wall,wall_x,wall_z,side,grain)
        elif self.style in BEAM_STYLES:
            self.prepare_beam(x0, wall, wall_x, wall_z, grain,rays)
        if self.wall_fold:
            gap=(face_x[wall]-self.wall_fold_center)/self.n
            normal_shade=1+.14*np.sign(gap)*(self.wall_fold/np.hypot(self.wall_fold,1.))
            corner=1-.11*np.exp(-abs(gap)/.050)
            multiplier=(normal_shade*corner)[:,None]
            self.background[wall]=(self.background[wall]*multiplier).clip(0,255)
            self.ambient[wall]=(self.ambient[wall]*multiplier).clip(0,255)
        if self.projector:
            self.draw_projector(x0,grain)

    def draw_projector(self,eye,grain):
        """An open view of the collimator housing on the light side of the sculpture."""
        n = self.n
        low,high = -2.13*n,-1.79*n
        radius = .34*n
        dx,dz = self.forward[0],self.forward[2]
        norm = dx*dx+dz*dz
        forward = eye[...,0]*dx+eye[...,2]*dz
        delta = forward**2-norm*(eye[...,0]**2+eye[...,2]**2-radius**2)
        along = (-forward-np.sqrt(np.maximum(0,delta)))/norm
        y = eye[...,1]+along*self.forward[1]
        x = eye[...,0]+along*dx
        z = eye[...,2]+along*dz
        wall = (delta>=0)&(y>=low)&(y<=high)&(along<self.canvas_depth)
        back = (low-eye[...,1])/self.forward[1]
        back_r = np.hypot(eye[...,0]+back*dx,eye[...,2]+back*dz)
        lid = (back_r<=radius)&(back<self.canvas_depth)&(~wall|(back<along))
        wall &= ~lid
        # Turned graphite housing and a narrow warm rim at the output end.
        shade = (np.maximum(0,x/radius)*.56+np.maximum(0,z/radius)*.44).clip(0,1)
        shell = [32,39,43]+shade[...,None]*[76,80,79]
        rim = np.exp(-((high-y)/(.018*n))**2)
        shell += rim[...,None]*[145,114,60]
        disk = np.cos(back_r/radius*54)
        lid_base = [34,44,51]+np.clip(1.1-back_r/radius,0,1)[...,None]*[20,21,19]+disk[...,None]*1.8
        self.background[wall] = (shell+grain[...,None])[wall].clip(0,255).astype(np.uint8)
        self.background[lid] = (lid_base+grain[...,None])[lid].clip(0,255).astype(np.uint8)
        self.canvas_depth[wall] = along[wall]
        self.canvas_depth[lid] = back[lid]
        stand_center = (low+high)*.5
        stand_radius = .092*n
        u,v = eye[...,0],eye[...,1]-stand_center
        a = self.forward[0]**2+self.forward[1]**2
        b = u*self.forward[0]+v*self.forward[1]
        discriminant = b*b-a*(u*u+v*v-stand_radius**2)
        stand_depth = (-b-np.sqrt(np.maximum(0,discriminant)))/a
        stand_z = eye[...,2]+stand_depth*self.forward[2]
        support = ((discriminant>=0)&(stand_z>=self.floor)&(stand_z<=-radius*.85)&
                   (stand_depth<self.canvas_depth))
        self.background[support] = (np.array([39,52,59])+grain[support,None]).clip(0,255).astype(np.uint8)
        self.canvas_depth[support] = stand_depth[support]
        cut = (wall|lid|support)[self.receives_shadow]
        self.rows,self.cols = self.rows[~cut],self.cols[~cut]
        self.receives_shadow &= ~(wall|lid|support)

    def prepare_beam(self,eye,wall,wall_x,wall_z,grain,rays):
        """A low-key stage with haze between the sculpture and its receiver."""
        n = self.n
        falloff = np.exp(-1.9*((wall_x/(.95*n))**2+(wall_z/(.88*n))**2))
        base = np.array([24,31,39])
        screen = base+falloff[...,None]*[181,165,137]
        floor = base*.67
        if self.style=="paper":
            edges = np.maximum(np.abs(wall_x)/(.61*n),np.abs(wall_z)/(.56*n))
            panel = edges<=1
            vignette = np.exp(-.65*((wall_x/n)**2+(wall_z/n)**2))
            fibres = np.sin(wall_x*6.5)*np.cos(wall_z*4.8+wall_x*2.1)*1.1
            blank = np.array([212,194,159])+vignette[...,None]*[26,24,23]+fibres[...,None]
            blank -= np.clip((edges-.992)*150,0,1)[...,None]*[18,17,13]
            screen = np.where(panel[...,None],blank,base+falloff[...,None]*[22,20,16])
            clipped = panel[self.receives_shadow]
            self.rows, self.cols = self.rows[clipped],self.cols[clipped]
            self.receives_shadow &= panel
        elif self.style in ("window","iris"):
            x_scale,z_scale = ((.46,.46) if self.style=="iris" else (.59,.58))
            radius = np.hypot(wall_x/(x_scale*n),wall_z/(z_scale*n))
            paper = np.array([218,205,173])+(1-np.minimum(radius,1.)**2)[...,None]*[19,17,14]
            ring = np.exp(-((radius-1.008)/.023)**2)
            plate = np.clip((1-radius)*75+.5,0,1)
            screen = base+falloff[...,None]*[25,22,20]+ring[...,None]*[62,47,31]
            screen = (1-plate[...,None])*screen+plate[...,None]*paper
            clipped = radius[self.receives_shadow]<1
            self.rows, self.cols = self.rows[clipped],self.cols[clipped]
            self.receives_shadow &= radius<1
        elif self.style=="gallery":
            # A single elliptical pool over a warm continuous plaster wall.
            radius = np.hypot(wall_x/(.68*n), (wall_z-.015*n)/(.60*n))
            pool = np.exp(-.85*radius**4)
            folds = np.sin(wall_x*.18+wall_z*.12)*np.sin(wall_z*.23)*1.5
            screen = np.array([50,42,39])+pool[...,None]*[192,177,147]+folds[...,None]
            floor = np.array([31,27,29])
            if self.environment == "indigo":
                screen = np.array([28,36,52])+pool[...,None]*[210,188,131]+folds[...,None]
                floor = np.array([19,27,39])
            elif self.environment == "limestone":
                haze = np.exp(-2.7*((wall_x/n+.32)**2+(wall_z/n-.25)**2))
                screen = np.array([93,103,109])+pool[...,None]*[145,123,90]+haze[...,None]*[21,20,16]+folds[...,None]
                floor = np.array([53,62,67])
            elif self.environment == 'patina':
                speckle=np.sin(wall_x*1.3+wall_z*.77)*np.cos(wall_z*1.12)*.78
                screen = [24,36,38]+pool[...,None]*[219,197,143]+(folds+speckle)[...,None]
                floor = np.array([20,32,35])
            elif self.environment == 'plaster':
                wash = np.exp(-.76*((wall_x/(.91*n))**2+((wall_z-.10*n)/(.86*n))**2))
                bounce = np.exp(-6*((wall_x/n+.80)**2+(wall_z/n+.12)**2))
                screen = [134,145,141]+wash[...,None]*[102,84,68]+bounce[...,None]*[11,11,8]+folds[...,None]
                floor = np.array([111,121,115])
            elif self.environment == 'bronze':
                wash = np.exp(-1.08*((wall_x/(.80*n))**2+((wall_z-.02*n)/(.71*n))**2))
                screen = [22,28,36]+wash[...,None]*[191,170,141]+folds[...,None]
                floor = np.array([22,27,36])
        self.background = (np.where(wall[...,None],screen,floor)+grain[...,None]).clip(0,255).astype(np.uint8)
        paper_ambient = {"paper":[62,56,48], "gallery":[58,49,46], "iris":[32,42,49]}.get(self.style, base)
        if self.environment == "indigo":
            paper_ambient = [29,36,55]
        elif self.environment == "limestone":
            paper_ambient = [54,64,72]
        elif self.environment == 'patina':
            paper_ambient = [31,40,46]
        elif self.environment == 'plaster':
            paper_ambient = [81,96,94]
        elif self.environment == 'bronze':
            paper_ambient = [24,29,39]
        self.ambient = (paper_ambient+.05*(screen-base)+grain[...,None]).clip(0,255).astype(np.uint8)
        if self.key_window is not None:
            inner,outer = np.asarray(self.key_window,dtype=float)
            if (outer<=inner).any():
                raise ValueError('Light-window outer bounds must exceed its inner bounds')
            xz = np.stack((wall_x,wall_z),axis=-1)
            amount = np.clip((outer-np.abs(xz))/(outer-inner),0.,1.)
            diffuse = np.prod(amount**2*(3-2*amount),axis=-1)
            surface = self.background[wall].astype(np.float32)
            ambient = self.ambient[wall].astype(np.float32)
            self.background[wall] = np.rint(ambient+(surface-ambient)*diffuse[wall,None]).astype(np.uint8)
        if self.key_disk is not None:
            inner,outer=np.asarray(self.key_disk,dtype=float)*self.n
            if not 0<inner<outer:
                raise ValueError('The light disk needs positive inner and outer radii')
            radius=np.hypot(wall_x,wall_z)
            amount=np.clip((outer-radius)/(outer-inner),0.,1.)
            diffuse=amount**2*(3-2*amount)
            surface=self.background[wall].astype(np.float32)
            ambient=self.ambient[wall].astype(np.float32)
            self.background[wall]=np.rint(ambient+(surface-ambient)*diffuse[wall,None]).astype(np.uint8)

        # Precompute a shared low-resolution view of the x/z light map through
        # the air. Visibility and the depth of the nearest object vary per frame.
        self.haze_step = 5
        eye = eye[::self.haze_step,::self.haze_step]
        if self.lens_distance:
            rays = rays[::self.haze_step,::self.haze_step]
        self.scattering = []
        light_x,light_z = self.light_origin
        ys = np.linspace((-1.79 if self.projector else -1.6)*n, self.wall, 41)
        for i,y in enumerate(ys):
            distance = (y-eye[...,1])/rays[...,1]
            point = eye+distance[...,None]*rays
            x,z = self.light_plane(point[...,0],point[...,2],y)
            cols = np.rint((x-light_x)*self.light_step).astype(np.int32)
            rows = np.rint((light_z-z)*self.light_step).astype(np.int32)
            inside = (cols>=0)&(cols<self.light_size)&(rows>=0)&(rows<self.light_size)
            weight = .8*np.exp(-2.2*((x/(.71*n))**2+(z/(.64*n))**2))*inside
            # Gentle fade at the light entry so the nearby plume has no hard edge.
            weight *= min(1,i/9,(len(ys)-1-i)/4)
            visible_depth=self.camera_depth(distance-self.lens_distance)
            self.scattering.append((visible_depth.astype(np.float32), self.optical_depth_coord(y),
                                    rows.clip(0,self.light_size-1), cols.clip(0,self.light_size-1),
                                    weight.astype(np.float32)))

    def scatter_beam(self,image,light,visible_depth):
        stop = visible_depth[::self.haze_step,::self.haze_step]
        haze = np.zeros(stop.shape,dtype=np.float32)
        for distance,y,rows,cols,weight in self.scattering:
            haze += weight * (distance<stop) * (light[rows,cols]>y)
        alpha = Image.fromarray(haze).resize((self.width,self.height),Image.Resampling.BILINEAR)
        tinted = np.asarray(alpha)[...,None]*np.array([2.10,1.89,1.45],dtype=np.float32)
        return (image+tinted).clip(0,255).astype(np.uint8)

    def transmission(self,lightspace):
        """Approximate one pass through each tinted material seen by a ray."""
        filters = np.array([[.17,.71,.81],[.87,.50,.18],[.48,.34,.77]],dtype=np.float32)
        paper = np.ones((len(self.rows),3),dtype=np.float32)
        for tint,coefficients in enumerate(filters):
            selected = np.repeat(self.color==tint,2)
            depth,_ = e04.rasterize(lightspace,self.tri[selected],self.light_size,self.light_size)
            occupancy = ndimage.gaussian_filter((depth<self.optical_depth_coord(self.wall)).astype(np.float32),
                                                self.penumbra*self.light_step,truncate=2.5)
            paper *= 1-occupancy[self.rows,self.cols,None]*(1-coefficients)
        return paper

    def absorption(self,lightspace,faces,normal):
        from optical_depth import thickness

        tint = np.array([[8.8,2.1,1.2],[1.2,4.4,9.6],[5.1,6.2,2.2]],dtype=np.float32)
        strengths = tint[self.color] if self.pigments is None else self.pigments
        world = faces.reshape(-1,3)[self.tri]
        winding = np.cross(world[:,1]-world[:,0],world[:,2]-world[:,0])
        inverted = (winding*np.repeat(normal,2,axis=0)).sum(axis=1)<0
        distance = thickness(lightspace,self.tri,inverted,self.light_size,weights=np.repeat(strengths,2,axis=0))
        factor = 2.2 if self.pigments is not None else 1.
        attenuation = np.exp(-np.maximum(distance,0)/(self.n*factor))
        blurred = ndimage.gaussian_filter(attenuation,(self.penumbra*self.light_step,
                                                        self.penumbra*self.light_step,0),truncate=2.5)
        if self.colored_shadow:
            domain = np.arange(self.n)-self.n//2
            x,z = self.light_origin
            row = np.rint((z+domain)*self.light_step).astype(int)
            col = np.rint((domain-x)*self.light_step).astype(int)
            self.wall_color_transfer = blurred[np.ix_(row,col)]
        return blurred[self.rows,self.cols]

    def dispersed_shadow(self,lightspace,central):
        """Split one fixed beam into three slightly different directions on the same wall."""
        slope = np.tan(np.deg2rad(self.prism_degrees))
        if self.prism_spectrum:
            sources=np.linspace(425,660,7)
            spectrum=np.exp(-.5*((sources[:,None]-[613,548,458])/[43,40,34])**2)
            weights=.62*spectrum/spectrum.sum(axis=0)
            refracted=(sources-sources.mean())/np.ptp(sources)*2
            offsets=slope*np.column_stack((refracted,-.34*refracted))
            offsets=np.concatenate((offsets,np.zeros((1,2))),axis=0)
            weights=np.vstack((weights,[.38,.38,.38]))
        else:
            offsets=slope*np.array(((.78,-.30),(0.,0.),(-1.,.34)))
            weights=np.eye(3)
        displacement = offsets*self.wall*self.light_step
        scale = self.penumbra*self.light_step
        pixels=np.zeros((len(self.rows),3),dtype=np.float32)
        flat=np.zeros((self.n,self.n,3),dtype=np.float32)
        resolution=self.light_size
        logical=np.arange(self.n)-self.n//2
        origin_x,origin_z=self.light_origin
        for channel,((dx,dz),weight) in enumerate(zip(offsets,weights)):
            if dx==0. and dz==0.:
                filled=central
            else:
                coordinate=lightspace.copy()
                coordinate[:,0]-=dx*lightspace[:,2]*self.light_step
                coordinate[:,1]+=dz*lightspace[:,2]*self.light_step
                first,_=e04.rasterize(coordinate,self.tri,resolution,resolution)
                filled=first<self.wall
            exposed=1.-ndimage.gaussian_filter(filled.astype(np.float32),scale,truncate=2.5)
            x,y=displacement[channel]
            column=np.rint(self.cols-x).astype(int).clip(0,resolution-1)
            row=np.rint(self.rows+y).astype(int).clip(0,resolution-1)
            pixels+=exposed[row,column,None]*weight
            r=np.rint((origin_z+logical)*self.light_step+y).astype(int)
            c=np.rint((logical-origin_x)*self.light_step-x).astype(int)
            flat+=exposed[np.ix_(r,c)][...,None]*weight
        self.wall_color_transfer=flat
        return pixels

    def glass_body(self,image,projected,index,body,normal,faces):
        from optical_depth import thickness

        packed = faces.reshape(-1,3)[self.tri]
        cross = np.cross(packed[:,1]-packed[:,0],packed[:,2]-packed[:,0])
        inward = (cross*np.repeat(normal,2,axis=0)).sum(1)<0
        filters = np.array([[11.4,2.2,1.3],[1.2,5.4,11.6],[5.7,6.5,2.4]])
        group = filters[self.color] if self.pigments is None else self.pigments/2.2
        path = thickness(projected,self.tri,inward,(self.width,self.height),weights=np.repeat(group,2,axis=0))[body]
        transmissive = np.exp(-np.maximum(path,0)/self.n)
        face = index[body]//2
        direction = normal[face]
        facing = np.clip(direction@(-self.forward),0,1)
        fresnel = .06+.90*(1-facing)**5
        incoming = self.light_vector
        half = incoming-self.forward
        half /= np.linalg.norm(half)
        warm = np.clip(direction@half,0,1)**46
        cool = np.clip(direction@np.array([.63,-.40,.66]),0,1)**26
        internal = np.clip(direction@[.47,.15,.86],0,1)
        tinted = np.power(transmissive,.44)
        back = (image[body].astype(np.float32)+internal[:,None]*[61,68,77])*tinted
        reflection = (np.array([73,87,104])+fresnel[:,None]*[63,73,90])*fresnel[:,None]
        pigment = np.array([[83,179,185],[228,148,66],[167,116,206]])[self.color[face]]
        if self.pigments is not None:
            pigment = 45+200*np.exp(-.14*self.pigments[face]/2.2)
        scattered = .48*(1-transmissive.mean(1))**.56*(.62+.65*internal)
        bright = warm[:,None]*[114,93,70]+cool[:,None]*[65,85,94]
        return (back*(1-fresnel[:,None])+reflection+bright+scattered[:,None]*pigment).clip(0,255).astype(np.uint8)

    def stage(self,origin,depth_floor,wall,wall_x,wall_z,side,grain):
        """Place the floating work over a low stone base in a warm projection room."""
        n=self.n
        radius=.49*n
        top=self.floor+.17*n
        spread=np.hypot(wall_x/(.91*n),(wall_z-.01*n)/(.80*n))
        pool=1/(1+np.exp(np.clip(8.6*(spread-.84),-40,40)))
        if self.style=="kiln":
            texture=(np.sin(wall_x*7.1+wall_z*2.6)*np.cos(wall_x*5.6-wall_z*10.9))
            ambient=np.exp(-.6*spread**2)
            warm=np.array([32,39,42])+ambient[...,None]*[171,154,127]+pool[...,None]*[23,13,7]
            warm+=np.where(wall,texture,0)[...,None]*1.3
        else:
            warm=np.array([49,56,56])+pool[...,None]*[170,142,103]+side[...,None]*[15,14,12]
        floor_point=origin+depth_floor[...,None]*self.forward
        platform_umbra=np.exp(-2.7*((floor_point[...,0]/(.72*n))**2+
                                       ((floor_point[...,1]-.15*n)/(.95*n))**2))
        ground=np.array([54,61,61])+side[...,None]*[25,22,18]-platform_umbra[...,None]*[28,26,22]
        canvas=np.where(wall[...,None],warm,ground)+grain[...,None]
        self.ambient=(np.array([27,34,37])+.08*(warm-[27,34,37])+grain[...,None]).clip(0,255).astype(np.uint8)

        top_distance=(top-origin[...,2])/self.forward[2]
        local_top=origin[...,:2]+top_distance[...,None]*self.forward[:2]
        cap=(np.linalg.norm(local_top,axis=-1)<=radius)&(top_distance<self.canvas_depth)
        view=self.forward[:2]
        linear=origin[...,:2]@view
        discriminant=linear**2-(view@view)*((origin[...,:2]**2).sum(axis=-1)-radius**2)
        near=(-linear-np.sqrt(np.maximum(0,discriminant)))/(view@view)
        side_z=origin[...,2]+near*self.forward[2]
        cylinder=(discriminant>=0)&(side_z>=self.floor)&(side_z<=top)&(near<self.canvas_depth)
        cylinder &= (~cap)|(near<top_distance)
        cap &= ~cylinder
        cap_color = [84,91,87]+7*side[...,None]+grain[...,None]
        angle=np.clip(-(origin[...,1]+near*self.forward[1])/radius,-1,1)
        shell_color=[35,42,43]+(12*angle+grain)[...,None]
        canvas[cap]=cap_color[cap]
        canvas[cylinder]=shell_color[cylinder]
        self.canvas_depth[cap]=top_distance[cap]
        self.canvas_depth[cylinder]=near[cylinder]
        self.background=canvas.clip(0,255).astype(np.uint8)
        # Keep the shadow receiver at wall depth after the background stage.
        active=self.receives_shadow.copy()
        self.rows=self.rows[~(cylinder|cap)[active]]
        self.cols=self.cols[~(cylinder|cap)[active]]
        self.receives_shadow &= ~(cylinder|cap)

    def render(self,faces,normal,fixed=None,carrier=None):
        positions = faces.reshape(-1,3)
        lightspace = self.light_coordinates(positions)
        if fixed is None:
            light,_ = e04.rasterize(lightspace,self.tri,self.light_size,self.light_size)
        else:
            active,static_light,static_view = fixed
            light,_ = self.raster_with_fixed(lightspace,active,static_light,self.light_size,self.light_size)
        lit_mask = light < self.optical_depth_coord(self.wall)
        if self.source_radius:
            shade = self.finite_source_shadow(lightspace,positions)
        else:
            shade = ndimage.gaussian_filter(lit_mask.astype(np.float32), self.penumbra*self.light_step,
                                            truncate=2.5)[self.rows,self.cols,None]
        self.shadow = lit_mask
        image = self.background.copy()
        if self.colored_shadow or self.prism_degrees or self.style in ("glass","absorption","window"):
            if self.prism_degrees:
                transmittance=self.dispersed_shadow(lightspace,lit_mask)
            elif self.style=='glass':
                transmittance=self.transmission(lightspace)
            else:
                transmittance=self.absorption(lightspace,faces,normal)
            original = image[self.receives_shadow].astype(np.float32)
            residual = self.ambient[self.receives_shadow].astype(np.float32)
            image[self.receives_shadow] = (residual+(original-residual)*transmittance).clip(0,255).astype(np.uint8)
        else:
            image[self.receives_shadow] = ((1-shade)*image[self.receives_shadow]
                                           +shade*self.ambient[self.receives_shadow]).astype(np.uint8)

        projected = self.view_coordinates(positions)
        if fixed is None:
            depth,index = e04.rasterize(projected,self.tri,self.width,self.height)
        else:
            depth,index = self.raster_with_fixed(projected,active,static_view,self.width,self.height)
        body = depth < self.canvas_depth
        wall_shadow = lit_mask[self.rows,self.cols]
        self.occluded_wall_fraction = float(np.count_nonzero(wall_shadow & body[self.receives_shadow])
                                            /max(1,np.count_nonzero(wall_shadow)))
        sun = np.maximum(0,normal@[-.27,-.91,.30])
        fill = np.maximum(0,normal@[.81,.15,.38])
        ambient = .22 + .17*(normal[:,2]+1)/2
        sheen = np.maximum(0,normal@[-.51,-.54,.65])**6
        seed = np.sin((faces[:,0,:]@[.97,2.74,.89]))*.045
        face_rgb = ((ambient+sun*.56+fill*.25+seed)[:,None]*PALETTE[self.color]
                    +sheen[:,None]*[49,42,29]).clip(0,255).astype(np.uint8)
        if self.translucent_body:
            image[body]=self.glass_body(image,projected,index,body,normal,faces)
        elif self.satin_vertices is not None:
            image[body] = self.shade_satin(normals=normal,projected=projected,indices=index,
                                          body=body,depth=depth,light=light)
        elif self.style == "kiln" or self.style in BEAM_STYLES:
            image[body]=self.shade_material(normal,index,body,depth,light)
        else:
            image[body] = face_rgb[index[body]//2]
        if self.style in BEAM_STYLES:
            image = self.scatter_beam(image,light,np.minimum(depth,self.canvas_depth))
        self.body = body
        if carrier is not None:
            from reef_carrier import composite
            image = composite(self,image,depth,carrier,e04.rasterize)
        return Image.fromarray(image).resize(self.size,Image.Resampling.BOX)

    def prepare_satin(self):
        corners = self.faces[:,:3]
        _, first, ids = np.unique(np.rint(corners.reshape(-1,3)*1e5).astype(np.int32),
                                 axis=0,return_index=True,return_inverse=True)
        difference = corners[:,1:] - corners[:,:1]
        areas = np.linalg.norm(np.cross(difference[:,0],difference[:,1]),axis=1)
        self.satin_vertices = ids.reshape((-1,3)), np.repeat(areas,3)
        if self.cavity_model is not None:
            from cavity_light import visibility
            occupancy,strength=self.cavity_model
            weights=self.satin_vertices[1]
            normal=np.column_stack([np.bincount(ids,weights=weights*self.normal[:,j].repeat(3))
                                    for j in range(3)])
            normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
            self.cavity_visibility=visibility(corners.reshape(-1,3)[first],normal,occupancy,self.n,strength)

    def shade_satin(self,normals,projected,indices,body,depth,light):
        ids, weights = self.satin_vertices
        vertex = np.column_stack([np.bincount(ids.ravel(),weights=weights*normals[:,j].repeat(3))
                                  for j in range(3)])
        vertex /= np.linalg.norm(vertex,axis=1,keepdims=True).clip(1e-8)
        face = indices[body]//2
        y,x = np.nonzero(body)
        corners = projected[self.tri[face*2]][:,:,:2]
        a,b,c = np.moveaxis(corners,1,0)
        ab,ac,relative = b-a,c-a,np.column_stack((x,y))-a
        determinant = ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
        safe = np.where(np.abs(determinant)>1e-10,determinant,1)
        second = (relative[:,0]*ac[:,1]-relative[:,1]*ac[:,0])/safe
        third = (relative[:,1]*ab[:,0]-relative[:,0]*ab[:,1])/safe
        barycentric = np.clip(np.column_stack((1-second-third,second,third)),0,1)
        if self.lens_distance:
            barycentric *= 1-projected[self.tri[face*2],2]/self.lens_distance
        barycentric /= barycentric.sum(axis=1,keepdims=True).clip(1e-8)
        direction = np.einsum('ni,nij->nj',barycentric,vertex[ids[face]])
        direction /= np.linalg.norm(direction,axis=1,keepdims=True).clip(1e-8)
        geometry = normals[face]
        agreement = np.clip(np.einsum('ij,ij->i',direction,geometry),.12,1)
        direction = agreement[:,None]*direction+(1-agreement[:,None])*geometry
        direction /= np.linalg.norm(direction,axis=1,keepdims=True).clip(1e-8)

        world = self.world_at_pixels(x,y,depth[body])
        targets = self.light_coordinates(world)
        column,row = np.rint(targets[:,:2]).astype(np.int32).T
        direct = np.maximum(0,direction @ self.light_vector)
        visibility = np.zeros(len(world))
        slope = (.16+.26*(1-direct))
        for du,dv in ((0,0),(-2,0),(2,0),(0,2),(0,-2)):
            nearest = light[(row+dv).clip(0,self.light_size-1),(column+du).clip(0,self.light_size-1)]
            visibility += np.clip((nearest-targets[:,2]+slope)/.54+.46,0,1)
        visibility *= .2
        dome = .35+.24*np.clip(.5+.5*direction[:,2],0,1)
        softbox = np.maximum(0,direction @ np.array([-.48,-.14,.86]))
        if self.cavity_visibility is not None:
            sky=(self.cavity_visibility[ids[face]]*barycentric).sum(1)
            dome*=sky
            softbox*=.7+.3*sky
        glow = np.maximum(0,direction @ np.array([.66,.40,.63]))
        edge = (1-np.clip(direction @ (-self.forward),0,1))**3
        speckle = np.sin(world @ [.87,.37,.54])*np.cos(world @ [-.22,.71,.28])
        palette = np.array(((130,164,158),(184,154,122),(158,146,129)))
        custom_palette = getattr(self,"satin_palette",None)
        if custom_palette is not None:
            palette = custom_palette
        elif self.environment == "indigo":
            palette = np.array(((127,172,177),(187,154,118),(150,158,181)))
        elif self.environment == "limestone":
            palette = np.array(((92,144,142),(181,146,97),(73,89,103)))
        elif self.environment == 'patina':
            originals = self.faces[face,:3]
            coordinate = np.einsum('ni,nij->nj',barycentric,originals)
            if self.clay_texture is None:
                rng = np.random.default_rng(87355)
                self.clay_texture = (rng.random((15,)*3),rng.random((37,)*3))
            material_space = (coordinate.T/self.n+.5).clip(0,1)
            coarse,grain = [ndimage.map_coordinates(field,material_space*(len(field)-1),order=1,mode='nearest')
                            for field in self.clay_texture]
            deposits = (.26+.49*coarse+.25*grain).clip(0,1)
            base = np.array(((76,114,103),(157,107,70),(172,163,142)))
            raised = np.array(((83,95,87),(59,72,56),(46,53,55)))
            if self.muted_body:
                base=np.array(((70,112,111),(80,123,120),(96,135,128)))
                raised=np.array(((49,64,60),(45,59,55),(40,54,50)))
            clay = base[self.color[face]]+deposits[:,None]*raised[self.color[face]]
            ambient = clay*(dome+.27*direct*visibility+.25*softbox)[:,None]
            sheen = (.55+.53*deposits)*softbox**8
            return (ambient+sheen[:,None]*[28,35,32]+edge[:,None]*[12,17,15]).clip(0,255).astype(np.uint8)
        elif self.environment == 'plaster':
            palette = np.array(((206,186,149),(103,142,139),(151,125,107)))
        elif self.environment == 'bronze':
            palette = np.array(((147,115,81),(104,136,132),(168,126,85)))
            toward = np.array([-.24,-.61,.75])-self.forward
            toward /= np.linalg.norm(toward)
            reflection = np.maximum(0,direction@toward)**19
            lit = palette[self.color[face]]*(.64*dome+.39*direct*visibility+.25*softbox)[:,None]
            return (lit+reflection[:,None]*[92,78,61]+(glow**2*edge)[:,None]*[69,90,98]).clip(0,255).astype(np.uint8)
        ambient = palette[self.color[face]]*(dome+.20*direct*visibility+.23*softbox+.010*speckle)[:,None]
        specular = softbox**6
        rgb = ambient+specular[:,None]*[17,21,22]+glow[:,None]*[10,8,6]+edge[:,None]*[9,11,10]
        key_color = getattr(self,"satin_light_color",None)
        ray_surface_color = getattr(self,"ray_surface_color",None)
        if ray_surface_color is not None:
            rgb = ray_surface_color(rgb,direction,world)
        elif key_color is not None:
            incident = direct*visibility*self.satin_light_strength
            rgb = rgb*(.84+incident[:,None]*.27*key_color) + incident[:,None]*18*key_color
        finish = getattr(self, "satin_finish", None)
        if finish is not None:
            rgb = finish(rgb, direction, world, projected, indices[body], x, y, visibility)
        return rgb.clip(0,255).astype(np.uint8)

    def shade_material(self,normals,indices,body,depth,light):
        y,x=np.nonzero(body)
        world=self.world_at_pixels(x,y,depth[body])
        origin_x,origin_z=self.light_origin
        light_x,light_z = self.light_plane(*world[:,[0,2,1]].T)
        col=np.clip(np.rint((light_x-origin_x)*self.light_step).astype(int),0,self.light_size-1)
        row=np.clip(np.rint((origin_z-light_z)*self.light_step).astype(int),0,self.light_size-1)
        visible = light[row,col]+.28>=self.optical_depth_coord(world[:,1])
        face=indices[body]//2
        direction=normals[face]
        if self.light_distance:
            source = -self.light_distance*np.array([self.light_slope[0],1,self.light_slope[1]])
            aim = source-world
            aim /= np.linalg.norm(aim,axis=1,keepdims=True)
            fact = np.clip(np.einsum("ij,ij->i",direction,aim),0,1)
        else:
            fact=np.clip(direction@self.light_vector,0,1)
        key=visible*(.24+.55*fact)
        fill=np.clip(direction@np.array([.44,.12,.91]),0,1)*.29
        half_vector=self.light_vector-self.forward
        half_vector/=np.linalg.norm(half_vector)
        gloss=np.power(np.clip(direction@half_vector,0,1),18)*visible
        rim=np.power(1-np.clip(direction@(-self.forward),0,1),3)
        mottled=np.sin(world@[3.19,1.33,.84])*np.cos(world@[-1.38,4.11,1.82])
        if self.style in ("glass","absorption","window"):
            palette = [[78,158,169],[214,115,43],[158,109,184]]
            gloss *= 1.65
            rim *= 1.7
        elif self.style=="paper":
            palette = [[139,166,202],[183,139,100],[209,208,188]]
        elif self.style=="gallery":
            palette = [[126,151,147],[157,139,115],[174,154,137]]
            gloss *= .47
            rim *= .56
        elif self.style=="iris":
            palette = [[74,140,147],[179,132,74],[159,144,160]]
        else:
            palette = [[108,158,149],[206,134,100],[194,202,186]]
        clay=np.asarray(palette)[self.color[face]]
        if self.pigments is not None:
            reflected = np.exp(-.22*self.pigments[face]/2.2)
            clay = (38+200*reflected).clip(0,255)
        diffuse=clay*(.24+key+fill+.04*mottled)[:,None]
        return (diffuse+gloss[:,None]*[56,47,39]+rim[:,None]*[18,25,24]).clip(0,255).astype(np.uint8)

    def wall_mask(self):
        n = self.n
        x = np.arange(n)-n//2
        x0,z0 = self.light_origin
        cols = np.rint((x-x0)*self.light_step).astype(int)
        rows = np.rint((z0+x)*self.light_step).astype(int)
        return self.shadow[np.ix_(rows,cols)]

    def projection_in_camera(self):
        rows,columns = np.nonzero(self.shadow)
        if not len(rows):
            return 0.
        origin_x,origin_z = self.light_origin
        scale = 1+self.wall/self.light_distance if self.light_distance else 1.
        x0 = (origin_x+columns/self.light_step)*scale
        z0 = (origin_z-rows/self.light_step)*scale
        if self.wall_fold:
            y=self.folded_depth(x0,0.,self.light_slope[0],1.)
        else:
            y=np.full(len(x0),self.wall)
        x = x0+y*self.light_slope[0]
        z = z0+y*self.light_slope[1]
        plane = np.column_stack((x,y,z))
        uvw = self.view_coordinates(plane)
        uu,vv = uvw[:,:2].T+.5
        return float(np.mean((uu>=0)&(uu<self.width)&(vv>=0)&(vv<self.height)&(z>=self.floor)))


def load_model(model, clearance, size, samples, smooth, style="slate", continuous=False, signed=False,
               penumbra=.25,tilt=(0.,0.),pigments=None,translucent_body=False,tight=False,projector=False,
               protect_thin=False,point_distance=0.,slab_relief=False,soft_normals=False,source_radius=0.,framing=None,
               solid_slabs=False,colored_shadow=False,relax_surface=None,cavity_strength=0.,implicit_field=False,
               prism_degrees=0.,prism_spectrum=False):
    description = json.loads(model.with_suffix(".json").read_bytes())
    n = description["n"]
    with np.load(model) as data:
        if solid_slabs:
            if any(axis != 1 for axis,_,_ in description["moves"]):
                raise ValueError("Whole slabs can only turn around the light axis")
            from continuous import solid_slab_surface
            faces,normal,color,tags = solid_slab_surface(data["points"],n,clearance,smooth,protect_thin=protect_thin,
                                                          sampled_fields=data.get('slab_fields'))
        elif slab_relief:
            if any(axis != 1 for axis,_,_ in description["moves"]):
                raise ValueError("Whole slabs can only turn around the light axis")
            from continuous import whole_slab_surface
            faces,normal,color,tags = whole_slab_surface(data["points"],n,clearance,smooth)
        elif implicit_field:
            from continuous import field_surface
            faces,normal,color,tags = field_surface(data['field'],n,clearance)
        elif signed:
            from continuous import volume_surface
            faces,normal,color,tags = volume_surface(data["points"],n,clearance,smooth,protect_thin=protect_thin)
        elif continuous:
            from continuous import continuous_surface
            faces,normal,color,tags = continuous_surface(data["points"],n,clearance,smooth)
        elif smooth:
            from rounded import rounded_surface
            faces,normal,color,tags = rounded_surface(data["points"],n,clearance,smooth)
        else:
            faces,normal,color,tags = surface(data["points"],n,clearance)
        if point_distance and "point_shadows" in data:
            expected_key = "point_shadows"
        elif "directional_shadows" in data and np.allclose(tilt,description.get("fit_tilt",(0,0))):
            expected_key = "directional_shadows"
        else:
            expected_key = "shadows"
        expected = data[expected_key].copy()
        targets = data["targets"].copy()
        cavity_voxels=data['points'].copy() if cavity_strength else None
    if relax_surface is not None:
        if not signed:
            raise ValueError('Surface relaxation requires a signed mesh with rigid slot boundaries.')
        from mesh_relax import relax
        passes,limit=relax_surface
        faces,normal=relax(faces,normal,tags,(n//3-clearance)*.5,int(passes),limit)
    if soft_normals:
        from continuous import smooth_normals
        normal = smooth_normals(faces,normal)
    scene = Scene(n,faces,normal,color,size,samples,style,penumbra,tilt,tight,projector,point_distance,source_radius)
    if cavity_voxels is not None:
        occupancy=np.zeros((n,)*3,dtype=bool)
        occupancy[tuple((cavity_voxels+n//2).T)]=True
        scene.cavity_model=(occupancy,cavity_strength)
    if framing is not None:
        camera = json.loads(framing.read_bytes())
        scene.camera_angles(camera["azimuth"],camera["elevation"])
        scene.wall = camera["wall_widths"]*n
        scene.focal_x = camera["center_x_widths"]*n
        scene.focal_z = camera["center_z_widths"]*n
        scene.ppu = scene.height/(camera["view_height_widths"]*n)
        scene.lens_distance = camera.get('lens_distance_widths',0.)*n
        angle=camera.get('wall_fold_degrees',0.)
        if angle:
            if abs(angle)>53 or style!='gallery' or source_radius or point_distance or projector:
                raise ValueError('Use a directional gallery light and a wall fold between −53° and 53°.')
            scene.wall_fold=np.tan(np.deg2rad(angle))
            scene.wall_fold_center=camera.get('wall_fold_x_widths',0.)*n
        if scene.lens_distance and (scene.lens_distance<2*n or translucent_body):
            raise ValueError('Use a camera at least two sculpture widths away and a matte body.')
        scene.prepare_canvas()
    scene.translucent_body = translucent_body
    if prism_degrees and (style!='gallery' or point_distance or translucent_body or colored_shadow or pigments is not None):
        raise ValueError('Prism dispersion requires a single directional beam and an opaque gallery sculpture.')
    scene.prism_degrees=prism_degrees
    scene.prism_spectrum=prism_spectrum
    if colored_shadow and (style!="gallery" or point_distance or translucent_body):
        raise ValueError("Colored gallery shadows require a directional beam and a matte sculpture.")
    scene.colored_shadow = colored_shadow
    if pigments is not None:
        if style not in ("absorption","window") and not colored_shadow:
            raise ValueError("Custom pigments require the absorption or window render style")
        recorded = json.loads(pigments.read_bytes())
        lookup = {tuple(row["slot"]):row["optical_absorption"] for row in recorded["materials"]}
        scene.pigments = np.array([lookup[tuple(tag)] for tag in tags],dtype=np.float32)
    return description,scene,tags,expected,targets


def transform(faces, normals, slots, axis, angle):
    transformed, direction = faces.copy(),normals.copy()
    transformed[slots] = rotate(faces[slots].reshape(-1,3),axis,angle).reshape(-1,4,3)
    direction[slots] = rotate(normals[slots],axis,angle)
    return transformed,direction


def sound(path,frames,events):
    rate = 48000
    times = np.arange(frames*rate//FPS)/rate
    signal = .003*np.sin(2*np.pi*63.7*times)
    signal += .002*np.sin(2*np.pi*95.4*times)
    rng = np.random.default_rng(19)
    for frame,accent in events:
        t = times-frame/FPS
        u = np.maximum(t,0)
        tone = (np.sin(2*np.pi*171*u) + .54*np.sin(2*np.pi*453*u) + .23*np.sin(2*np.pi*876*u))
        onset = (1-np.exp(-u/.004))*np.exp(-u/.039)
        signal += .13*tone*onset
        signal += rng.normal(0,.016,len(t))*onset
        if accent:
            bell = np.sin(2*np.pi*accent*u)+.15*np.sin(2*np.pi*accent*2.29*u)
            signal += .057*bell*(1-np.exp(-u/.018))*np.exp(-u/.34)
    signal *= np.minimum(1,times/.20)*np.minimum(1,(frames/FPS-times)/.24)
    with wave.open(str(path),"wb") as file:
        file.setparams((1,2,rate,0,"NONE",""))
        file.writeframes((32767*signal.clip(-1,1)).astype("<i2").tobytes())


def movement_score(path,frames,events,motion,rest,moves,style):
    """Synthesize a quiet stereo track from the actual move and hold times."""
    rate = 48000
    time = np.arange(frames*rate//FPS)/rate
    rng = np.random.default_rng(1407 if style == "nocturne" else 1408)
    phases = rng.uniform(0, 2*np.pi, 6)
    pitches = (54.,81.,109.,136.,161.,215.) if style == "nocturne" else (49.,73.4,98.,146.8,196.,247.)
    room = np.zeros((len(time),2),dtype=float)
    for i,(f,phase) in enumerate(zip(pitches,phases)):
        sway = .48+.52*np.sin(2*np.pi*(.07+.013*i)*time+phase)**2
        wavelet = np.sin(2*np.pi*f*time+phase+.18*np.sin(2*np.pi*.21*time)) * sway
        room += wavelet[:,None] * np.array((.0047-.0004*i,.0028+.0003*i))
    noise = rng.normal(0,1,len(time))
    rumble = dsp.sosfilt(dsp.butter(2,(100,520),btype="bandpass",fs=rate,output="sos"),noise)
    dry = dsp.sosfilt(dsp.butter(2,(260,2500),btype="bandpass",fs=rate,output="sos"),noise)
    rise = .5+.5*np.sin(2*np.pi*.12*time+.5)
    room += (.029*rumble*rise)[:,None]
    frame = 0
    for (axis,layer,sign),span,hold,event in zip(moves,motion,rest,events):
        frame += hold
        proportion = np.clip((time-frame/FPS)/(span/FPS),0,1)
        weight = np.sin(np.pi*proportion)**2
        hum = np.sin(2*np.pi*(92+13*layer+10*axis)*time + .6*np.sin(4*proportion))
        center = (.5+.11*sign-.17*layer)
        pan = np.sqrt((1-center,center))
        room += ((.022*hum+.047*dry)*weight)[:,None]*pan
        frame += span
        end, note = event
        tail = np.maximum(0,time-end/FPS)
        grip = (1-np.exp(-tail/.004))*np.exp(-tail/.037)
        wood = np.sin(2*np.pi*(170+29*axis)*tail)+.29*np.sin(2*np.pi*(460+42*layer)*tail)
        room += ((.055*wood+.039*dry)*grip)[:,None]*pan[::-1]
        if note:
            voice = note*.5 if style == "nocturne" else note*.75
            partial = np.sin(2*np.pi*voice*tail) + .27*np.sin(2*np.pi*voice*2.51*tail)
            bloom = (1-np.exp(-tail/.045))*np.exp(-tail/.60)
            room += (.039*partial*bloom)[:,None]*np.sqrt((.52,.48))
    envelope = np.clip(time/.42,0,1)*np.clip((frames/FPS-time)/.57,0,1)
    with wave.open(str(path),"wb") as file:
        file.setparams((2,2,rate,0,"NONE",""))
        file.writeframes((32767*(room*envelope[:,None]).clip(-1,1)).astype("<i2").tobytes())


def edit_timing(checkpoints, moves, timing=None):
    if timing=="tour":
        motion = [13 if i in checkpoints else 7 for i in range(moves)]
        rest = [22 if i in checkpoints else 4 for i in range(moves)]+[30]
    elif timing=="deliberate":
        motion = [26 if i==0 else 21 if i==1 else 15 for i in range(moves)]
        rest = [36 if i in checkpoints else 6 if i==2 else 3 for i in range(moves)]+[61]
    elif timing=="held-wave":
        if moves!=7 or checkpoints!=[0,3,7]:
            raise ValueError("Held-wave timing expects three scenes at turns 0, 3 and 7.")
        motion = [25,12,11,12,11,13,12]
        rest = [30,2,2,46,1,2,1,53]
    else:
        motion = [20 if i in checkpoints else 12 for i in range(moves)]
        rest = [36 if i in checkpoints else 2 for i in range(moves)]+[66]
    time = 0
    events = []
    pitches = [0,392,523.25,659.25,698.46,783.99]
    for i,steps in enumerate(motion):
        time += rest[i]+steps
        index = checkpoints.index(i+1) if i+1 in checkpoints else 0
        events.append((time,pitches[1+(index-1)%(len(pitches)-1)] if index else 0))
    return motion,rest,time+rest[-1],events


def render_study(model, output, size, clearance, movie, smooth, style, continuous=False, signed=False,
                 penumbra=.25,tilt=(0.,0.),pigments=None,translucent_body=False,tight=False,timing=None,
                 projector=False,protect_thin=False,score=None,point_distance=0.,slab_relief=False,soft_normals=False,
                 source_radius=0.,framing=None,satin=False,solid_slabs=False,environment=None,colored_shadow=False,
                 relax_surface=None,cavity_strength=0.,implicit_field=False,prism_degrees=0.,prism_spectrum=False):
    output.mkdir(parents=True,exist_ok=True)
    info,scene,tags,expected,targets = load_model(model,clearance,size,2,smooth,style,continuous,signed,penumbra,tilt,
                                                  pigments,translucent_body,tight,projector,protect_thin,point_distance,slab_relief,
                                                  soft_normals,source_radius,framing,solid_slabs,colored_shadow,relax_surface,
                                                  cavity_strength,implicit_field,prism_degrees,prism_spectrum)
    if satin:
        if style != "gallery" or not (signed or slab_relief or solid_slabs or continuous) or translucent_body or point_distance:
            raise ValueError("Satin requires the opaque directional gallery and a curved mesh.")
        scene.prepare_satin()
    if environment:
        if style!="gallery":
            raise ValueError("Color environments require the gallery stage.")
        scene.environment=environment
        scene.prepare_canvas()
    aperture = transmitted_targets = None
    if style=="iris":
        with np.load(model) as source:
            aperture = source["aperture"] if "aperture" in source else None
            transmitted_targets = source["transmitted_targets"] if "transmitted_targets" in source else None
    faces, normals = scene.faces, scene.normal
    stills, report = [], []
    moves = info["moves"]
    checkpoints = info.get("checkpoints",[0,1,len(moves)])
    motion, rest, total, events = edit_timing(checkpoints,len(moves),timing or info.get("timing"))
    encoder, temp = None,None
    if movie:
        temp = TemporaryDirectory(dir=output)
        outfile = Path(temp.name)/"layer-turns.mp4"
        soundtrack = Path(temp.name)/"clicks.wav"
        if score:
            movement_score(soundtrack,total,events,motion,rest,moves,score)
        else:
            sound(soundtrack,total,events)
        w,h = size
        args = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}",
                "-r",str(FPS),"-i","-","-i",str(soundtrack),"-c:a","aac","-b:a","128k",
                "-c:v","libx264","-crf","17","-pix_fmt","yuv420p",
                "-movflags","+faststart",str(outfile)]
        encoder = subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        for state in range(len(moves)+1):
            still = scene.render(faces,normals)
            stills.append(still)
            still.save(output/f"state-{state}.png")
            expected_index = checkpoints.index(state) if state in checkpoints else None
            checked = target_iou = None
            if expected_index is not None:
                observed = scene.wall_mask()
                reference = expected[expected_index]
                checked = np.count_nonzero(observed & reference)/np.count_nonzero(observed | reference)
                target = targets[expected_index]
                target_iou = np.count_nonzero(observed & target)/np.count_nonzero(observed | target)
            report.append({"state":state,"wall_vs_voxel_iou":checked,
                           "wall_vs_target_iou":target_iou,
                           "sculpture_pixels":int(scene.body.sum()),"visible_wall_samples":int(scene.shadow.sum()),
                           "projection_in_camera_fraction":scene.projection_in_camera(),
                           "wall_occluded_by_sculpture_fraction":scene.occluded_wall_fraction})
            if aperture is not None and expected_index is not None:
                glow = aperture&~observed
                goal = transmitted_targets[expected_index]
                report[-1]["transmitted_light_iou"] = np.count_nonzero(glow&goal)/max(1,np.count_nonzero(glow|goal))
            if source_radius and expected_index is not None:
                probability = scene.finite_shadow
                outline = probability>=.50
                report[-1]["finite_source_target_iou"] = np.count_nonzero(outline&target)/max(1,np.count_nonzero(outline|target))
                report[-1]["partial_shadow_samples"] = int(np.count_nonzero((probability>0)&(probability<1)))
            if encoder:
                for _ in range(rest[state]):
                    encoder.stdin.write(still.tobytes())
            if state==len(moves):
                break
            axis,layer,sign = moves[state]
            moving = layer_mask(tags,scene.n,axis,layer)
            report[-1]["moving_faces"] = int(moving.sum())
            report[-1]["fixed_faces"] = int((~moving).sum())
            if encoder:
                fixed = scene.fixed_piece_buffers(faces,moving)
                for frame in range(1,motion[state]+1):
                    p = frame/(motion[state]+1)
                    angle = (3*p*p-2*p*p*p)*sign*np.pi/2
                    animated, direction = transform(faces,normals,moving,axis,angle)
                    encoder.stdin.write(scene.render(animated,direction,fixed).tobytes())
            angle = sign*np.pi/2
            faces, normals = transform(faces,normals,moving,axis,angle)
            tags[moving] = np.rint(rotate(tags[moving],axis,angle)).astype(tags.dtype)
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg encoding failed")
            outfile.replace(output/outfile.name)
        sheet = Image.new("RGB",(min(3,len(stills))*480,((len(stills)+2)//3)*270),"#1e2529")
        for i,still in enumerate(stills):
            sheet.paste(still.resize((480,270),Image.Resampling.LANCZOS),(480*(i%3),270*(i//3)))
        sheet.save(output/"sequence.png")
        triptych = Image.new("RGB",(len(checkpoints)*480,270))
        for i,state in enumerate(checkpoints):
            triptych.paste(stills[state].resize((480,270),Image.Resampling.LANCZOS),(480*i,0))
        triptych.save(output/"three-shadows.png")
        (output/"render.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report),flush=True)
    finally:
        if encoder and encoder.poll() is None:
            encoder.stdin.close()
            encoder.wait()
        if temp:
            temp.cleanup()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--size",nargs=2,type=int,default=SIZE)
    parser.add_argument("--clearance",type=float,default=.32)
    parser.add_argument("--smooth",type=float,default=0)
    parser.add_argument("--style",choices=("slate","chamber","kiln",*BEAM_STYLES),default="slate")
    parser.add_argument("--movie",action="store_true")
    surface_mode = parser.add_mutually_exclusive_group()
    surface_mode.add_argument("--continuous",action="store_true")
    surface_mode.add_argument("--signed",action="store_true")
    surface_mode.add_argument("--slab-relief",action="store_true")
    surface_mode.add_argument("--solid-slabs",action="store_true")
    parser.add_argument("--penumbra",type=float,default=.25)
    parser.add_argument("--tilt",type=float,nargs=2,default=(0.,0.),metavar=("YAW_DEG","PITCH_DEG"))
    parser.add_argument("--pigments",type=Path)
    parser.add_argument("--translucent-body",action="store_true")
    parser.add_argument("--tight",action="store_true")
    parser.add_argument("--timing",choices=("tour","deliberate","held-wave"))
    parser.add_argument("--projector",action="store_true")
    parser.add_argument("--protect-thin",action="store_true")
    parser.add_argument("--score",choices=("nocturne","tidal"))
    parser.add_argument("--point-distance",type=float,default=0.)
    parser.add_argument("--soft-normals",action="store_true")
    parser.add_argument("--source-radius",type=float,default=0.,help="Use a finite emitting disc of this radius in grid units")
    parser.add_argument("--framing",type=Path)
    parser.add_argument("--satin",action="store_true")
    parser.add_argument("--environment",choices=("indigo","limestone","patina","plaster","bronze"))
    parser.add_argument("--colored-shadow",action="store_true")
    parser.add_argument("--relax-surface",type=float,nargs=2,metavar=("PASSES","MAX_GRID_DISPLACEMENT"))
    parser.add_argument("--cavity-strength",type=float,default=0.)
    parser.add_argument("--implicit-field",action='store_true')
    parser.add_argument("--prism",type=float,default=0.,help="Maximum separation of the fixed color rays in degrees")
    parser.add_argument("--prism-spectrum",action='store_true')
    args = parser.parse_args()
    if args.protect_thin and not (args.signed or args.solid_slabs):
        parser.error("--protect-thin requires a signed surface")
    if args.soft_normals and not (args.signed or args.continuous or args.slab_relief or args.solid_slabs):
        parser.error("--soft-normals requires a signed surface or a relief")
    if args.relax_surface and (not args.signed or args.relax_surface[0]%1!=0):
        parser.error("--relax-surface requires a signed mesh and a whole number of passes")
    if not 0<=args.cavity_strength<=1 or (args.cavity_strength and not (args.signed and args.satin)):
        parser.error("--cavity-strength needs a signed satin mesh and strength between zero and one")
    if args.implicit_field and not args.signed:
        parser.error("--implicit-field requires --signed and a saved signed field in the archive")
    if not 0<=args.prism<=5:
        parser.error("--prism must be between zero and five degrees")
    if args.prism_spectrum and not args.prism:
        parser.error("--prism-spectrum requires a nonzero --prism angle")
    render_study(args.model,args.output,tuple(args.size),args.clearance,args.movie,args.smooth,args.style,
                 args.continuous,args.signed,args.penumbra,tuple(args.tilt),args.pigments,args.translucent_body,
                 args.tight,args.timing,args.projector,args.protect_thin,args.score,args.point_distance,args.slab_relief,
                 args.soft_normals,args.source_radius,args.framing,args.satin,args.solid_slabs,args.environment,
                 args.colored_shadow,args.relax_surface,args.cavity_strength,args.implicit_field,args.prism,
                 args.prism_spectrum)
