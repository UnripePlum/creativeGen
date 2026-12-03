"""Light the clock with a continuous daylight-to-moonlight cycle."""

import numpy as np
from PIL import Image


# One time period per pose, from 06:00 past midnight and back to dawn.
NUMERIC_LIGHT = np.array([
    (231,153,89), (240,183,105), (231,192,130), (224,195,139),
    (227,188,120), (239,167,95), (232,135,87), (133,168,224),
    (131,175,234), (127,173,232), (128,170,229), (142,171,222),
], dtype=float)
WARMTH = np.array([.95,1.,1.,.90,.95,1.,.82,.07,0.,0.,0.,.12])
STRENGTH = np.array([.92,1.05,1.06,1.08,1.04,1.03,.88,.68,.68,.66,.65,.70])


def cycle(table, time):
    index = int(np.floor(time))
    fraction = time-index
    blend = fraction*fraction*(3.-2.*fraction)
    return table[index%12]*(1.-blend) + table[(index+1)%12]*blend


class Daylight:
    """Integrate atmospheric scatter along the lamp rays that reach the cube and wall."""

    def __init__(self, scene):
        self.scene = scene
        self.original_background = scene.background.copy()
        n = scene.n
        slopes = scene.beam_slopes[0]
        self.outgoing = np.array((slopes[0],1.,slopes[1]))
        self.mirror = -1.69*n*self.outgoing
        opening = scene.world_at_pixels(np.array((scene.width*.871,)),np.array((-22.,)),
                                        np.array((scene.camera_depth(-1.35*n),)))[0]
        self.incoming = self.mirror-opening
        self.incoming /= np.linalg.norm(self.incoming)
        self.normal = self.outgoing/np.linalg.norm(self.outgoing)-self.incoming
        self.normal /= np.linalg.norm(self.normal)
        self.mirror_mask, self.mirror_gloss, self.mirror_edge = self.prepare_reflector()
        self.grid = self.prepare_beam()
        self.set_time(0.)

    def camera_rays(self, xx, yy):
        scene = self.scene
        u = scene.focal_x+(xx+.5-scene.width/2)/scene.ppu
        v = scene.focal_z-(yy+.5-scene.height/2)/scene.ppu
        screen = (u[...,None]*scene.right+v[...,None]*scene.up).reshape(-1,3)
        focus = scene.focal_x*scene.right+scene.focal_z*scene.up
        if scene.lens_distance:
            sight = scene.forward+(screen-focus)/scene.lens_distance
        else:
            sight = np.broadcast_to(scene.forward,screen.shape)
        return screen,sight

    def optical_coordinates(self, points):
        slopes = self.scene.beam_slopes[0]
        return points[:,(0,2)]-points[:,1,None]*slopes

    def beam_radius(self, coordinates):
        return np.linalg.norm(coordinates/(self.scene.n*np.array((.325,.226))),axis=1)

    def prepare_reflector(self):
        scene = self.scene
        yy,xx = np.mgrid[:scene.height,:scene.width]
        origin,sight = self.camera_rays(xx,yy)
        incidence = sight @ self.normal
        distance = ((self.mirror-origin)@self.normal)/np.where(abs(incidence)>1.e-6,incidence,1.e-6)
        position = origin+distance[:,None]*sight
        optical = self.optical_coordinates(position)
        radius = self.beam_radius(optical).reshape(xx.shape)
        depth = scene.camera_depth(distance).reshape(xx.shape)
        mask = (radius<1.09)&(depth<scene.canvas_depth)
        if scene.lens_distance:
            mask &= distance.reshape(xx.shape)>-scene.lens_distance
        scene.canvas_depth[mask] = depth[mask]
        radius = radius[mask]
        other = optical.reshape(*xx.shape,2)[mask]/scene.n
        specular = np.exp(-((other[:,0]*.61+other[:,1]-.058)/.075)**2)
        gloss = .37+.57*specular + .12*(1.-radius)
        edge = np.clip((radius-1.01)/.06,0,1)*np.clip((1.09-radius)/.024,0,1)
        return mask, gloss, edge

    def prepare_beam(self):
        scene = self.scene
        stride = 4
        yy,xx = np.mgrid[2:scene.height:stride,2:scene.width:stride]
        screen,sight = self.camera_rays(xx,yy)
        n = scene.n
        samples = np.linspace(-2.14,2.22,74)*n
        exposure = []
        incoming_exposure = []
        x0,z0 = scene.light_origin
        for distance in samples:
            points = screen+distance*sight
            y = points[:,1]
            optical = self.optical_coordinates(points)
            horizontal,vertical = optical.T
            rim = self.beam_radius(optical)
            from_reflector = (points-self.mirror)@self.normal
            present = (rim<1.) & (from_reflector>0.) & (y<scene.receiver_depth)
            indices = np.flatnonzero(present)
            col = np.rint((horizontal[indices]-x0)*scene.light_step).astype(int)
            row = np.rint((z0-vertical[indices])*scene.light_step).astype(int)
            edge = np.clip((1.-rim[indices])/.25,0.,1.)
            density = edge*(.80+.20*edge)
            exposure.append((scene.camera_depth(distance),indices,row,col,y[indices],density))

            travel = from_reflector/(self.incoming@self.normal)
            footprint = points-travel[:,None]*self.incoming
            entry_rim = self.beam_radius(self.optical_coordinates(footprint))
            entry = np.flatnonzero((travel<0.)&(travel>-2.8*n)&(entry_rim<1.))
            feather = np.clip((1.-entry_rim[entry])/.31,0.,1.)
            incoming_exposure.append((scene.camera_depth(distance),entry,feather))
        return yy,xx,exposure,incoming_exposure

    def set_time(self, time):
        scene = self.scene
        warm = cycle(WARMTH,time)
        self.tint = cycle(NUMERIC_LIGHT,time)
        self.power = cycle(STRENGTH,time)
        cool = 1.-warm
        scene.background = self.original_background * (
            warm*np.array((1.10,1.00,.86)) + cool*np.array((.63,.77,.98)))
        reflector = self.mirror_gloss[:,None]*(.49*self.tint+np.array((31.,35.,38.)))
        reflector += self.mirror_edge[:,None]*(.44*self.tint+np.array((19.,23.,29.)))
        scene.background[self.mirror_mask] = reflector
        scene.satin_light_color = self.tint/self.tint.max()
        scene.satin_light_strength = self.power
        self.sky = warm*np.array((223.,215.,192.)) + cool*np.array((190.,215.,233.))

    def scatter(self, camera_depth, light):
        scene = self.scene
        yy,xx,samples,incoming = self.grid
        stop = camera_depth[yy,xx].ravel()
        radiance = np.zeros(stop.shape,dtype=np.float32)
        for view_depth,indices,row,col,depth,density in samples:
            reaches = (view_depth<stop[indices]) & (light[row,col]>=depth)
            radiance[indices] += reaches*density
        for view_depth,indices,density in incoming:
            radiance[indices] += (view_depth<stop[indices])*density*1.90
        level = radiance.reshape(yy.shape)/len(samples)
        haze = Image.fromarray(level)
        scale = np.asarray(haze.resize(scene.size,Image.Resampling.BILINEAR))
        return scale[...,None]*self.tint*.86*self.power
