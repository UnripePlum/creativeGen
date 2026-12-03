"""A straight-ray field shared by the air, the cube and the wall."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

from search import rotate
from twelve_hours_room import RoomLighting


@dataclass
class RayField:
    """Each texel is one ray ID, with inlet power and first opaque hit."""

    source: np.ndarray
    hit: np.ndarray

    def at(self, row, col, depth, bias=0.):
        return self.source[row,col]*(self.hit[row,col]+bias >= depth)

    def plane(self, depth):
        return self.source*(self.hit >= depth)


def response(value, low, high):
    level = np.clip((value-low)/(high-low),0.,1.)
    return level**2*(3.-2.*level)


class ConnectedRoom(RoomLighting):
    """The same launched ray IDs light the fog, the sculpture, and each receiver."""

    ports = ((-2.26,0.,0.,.319,.229),(-2.11,0.,.025,.365,.296))

    def __init__(self, scene, bare_wall=False, clear_inlets=False):
        self.bare_wall = bare_wall
        self.clear_inlets = clear_inlets
        windows = scene.segment_indices()
        multiplicity = np.bincount(np.concatenate(windows),minlength=scene.light_size**2)
        self.windows = [window[multiplicity[window]==1] for window in windows]
        self.source = self.make_sources(scene)
        self.surface_normals = tuple(
            rotate(np.array([[-sx,-1.,-sz]]),2,-np.deg2rad(yaw))[0]
            for (sx,sz),yaw in zip(scene.beam_slopes,scene.beams)
        )
        super().__init__(scene)
        for i,(wall,weight,rows,cols) in enumerate(scene.screens):
            exposed = ~self.architecture_visible[wall]
            scene.screens[i] = (wall&~self.architecture_visible,weight[exposed],rows[exposed],cols[exposed])
        self.static_hits = self.trace_room()
        scene.ray_surface_color = self.surface_light

    def trace_room(self):
        """Clip architecture to the forward half-space of each inlet."""
        scene = self.scene
        stops = []
        for i,(entry,*_) in enumerate(self.ports):
            scene.use_lamp(i)
            triangles = rotate(self.architecture.reshape(-1,3)*scene.n,2,
                               np.deg2rad(scene.beams[i])).reshape(-1,3,3)
            plane = entry*scene.n+.003
            signed = triangles[:,:,1]-plane
            ahead = signed>=0.
            fully_ahead = ahead.all(axis=1)
            crossing = ahead.any(axis=1)&~fully_ahead
            pieces = [triangles[fully_ahead]]
            for triangle,side in zip(triangles[crossing],ahead[crossing]):
                clipped = []
                for j in range(3):
                    a,b = triangle[j-1],triangle[j]
                    if side[j-1]!=side[j]:
                        clipped.append(a+(b-a)*((plane-a[1])/(b[1]-a[1])))
                    if side[j]:
                        clipped.append(b)
                pieces.append(np.asarray([clipped[:3]]))
                if len(clipped)==4:
                    pieces.append(np.asarray([[clipped[0],clipped[2],clipped[3]]]))
            clipped = np.concatenate(pieces).reshape(-1,3)
            projected = scene.light_coordinates(clipped)
            tri = np.arange(len(projected),dtype=np.int32).reshape(-1,3)
            depth,_ = scene.rasterize(projected,tri,scene.light_size,scene.light_size)
            stops.append(depth)
        scene.use_lamp(0)
        return stops

    def make_sources(self, scene):
        shape = (scene.light_size,)*2
        coordinate = np.arange(scene.light_size)/scene.light_step
        x,z = np.meshgrid((scene.light_origin[0]+coordinate)/scene.n,
                          (scene.light_origin[1]-coordinate)/scene.n)
        openings = tuple(((abs(x-u)<rx)&(abs(z-v)<rz))
                         for _,u,v,rx,rz in self.ports)
        if self.clear_inlets:
            return tuple(window.astype(np.float32) for window in openings)
        front = np.zeros(shape, dtype=np.float32)
        calibration = scene.filter_weights.ravel() if scene.filter_weights is not None else np.ones(front.size)
        # Balance flux at the inlet. The unequal density of the engraved
        # apertures is fixed for every cubie pose.
        for window in self.windows:
            opening = calibration[window]
            if not np.any(opening):
                raise ValueError("A clock aperture has no transmitting rays")
            front.ravel()[window] = opening*len(window)/opening.sum()
        if scene.sky_weights is None:
            raise ValueError("Connected light needs the fixed sky plate")
        sky = scene.sky_weights.astype(np.float32)
        for aperture,opening in zip((front,sky),openings):
            if np.any((aperture>0.)&~opening):
                raise ValueError("The supported ray field extends outside its inlet")
        return front,sky

    def trace(self, index, intersections):
        return RayField(self.source[index],np.minimum(intersections,self.static_hits[index]))

    def readings(self, fields):
        scene = self.scene
        wall = scene.receiver_depth
        outputs = []
        for i,field in enumerate(fields):
            emitted = field.source>0.
            arrival = field.plane(wall)
            reached = arrival>0.
            entry = self.ports[i][0]*scene.n
            assert np.all(field.hit[emitted]>entry)
            assert np.array_equal(reached,emitted&(field.hit>=wall))
            outputs.append(dict(launched=int(emitted.sum()),arrived=int(reached.sum()),
                                blocked=int((emitted&~reached).sum()),
                                architecture=int((emitted&(self.static_hits[i]<wall)).sum())))
        front = fields[0].plane(wall).ravel()
        clock = np.array([front[window].mean() for window in self.windows])
        return outputs,clock

    def example_paths(self, fields):
        """Export the inlet, impact, and receiver coordinates of actual rays."""
        scene = self.scene
        x0,z0 = scene.light_origin
        result = []
        for i,field in enumerate(fields):
            entry = self.ports[i][0]*scene.n
            wall = scene.receiver_depth
            sx,sz = scene.beam_slopes[i]
            angle = np.deg2rad(scene.beams[i])
            scene.use_lamp(i)
            source = field.source>0.
            for arrives in (True,False):
                valid = source & ((field.hit>=wall)==arrives)
                if not arrives:
                    # Find a cube impact rather than a piece of room hardware.
                    valid &= field.hit<self.static_hits[i]
                core = ndimage.distance_transform_edt(valid)
                row,col = np.unravel_index(core.argmax(),core.shape)
                u,v = x0+col/scene.light_step,z0-row/scene.light_step
                stop = wall if arrives else float(field.hit[row,col])
                stations = np.array((entry,(entry+stop)/2.,stop))
                local = np.column_stack((u+sx*stations,stations,v+sz*stations))
                path = rotate(local,2,-angle)
                uv = scene.light_coordinates(rotate(path,2,angle))[:,:2]
                np.testing.assert_allclose(uv,np.broadcast_to((col,row),uv.shape),atol=1.e-7)
                assert field.at(row,col,entry)==field.source[row,col]>0.
                assert bool(field.at(row,col,wall))==arrives
                result.append(dict(branch=i,ray_id=[int(row),int(col)],reaches_wall=arrives,
                                   path_3d=path.tolist(),screen=scene.view_coordinates(path)[:,:2].tolist()))
        scene.use_lamp(0)
        return result

    def receiver(self, field, index):
        """The wall finish acts on deposited flux only after the ray arrives."""
        arrival = field.plane(self.scene.receiver_depth)
        if self.bare_wall:
            # The matte wall displays local irradiance. Only the fixed
            # camera exposure can clip a bright sample.
            return np.clip(arrival,0.,1.)
        if index:
            profile = self.scene.profile or {}
            blur = profile.get("receiver_diffusion",.76)*self.scene.light_step
            diffuse = ndimage.gaussian_filter(arrival,blur,truncate=2.5)
            return response(diffuse,*profile.get("sky_levels",(.24,.68)))
        finish = np.zeros_like(arrival)
        for window in self.windows:
            values = arrival.ravel()[window]
            # Each frosted strip mixes light deposited inside that same strip.
            # Its scatter kernel has unit mass and no pose-specific state.
            finish.ravel()[window] = .994*values.mean() + .006*values
        return response(finish,.29,.67)

    def prepare_beam(self):
        scene = self.scene
        yy,xx = np.mgrid[1:scene.height:3,1:scene.width:3]
        screen,sight = self.camera_rays(xx,yy)
        n = scene.n
        x0,z0 = scene.light_origin
        count = 110
        layers = []
        for i,(entry,u,v,rx,rz) in enumerate(self.ports):
            angle = np.deg2rad(scene.beams[i])
            origin,direction = rotate(screen,2,angle),rotate(sight,2,angle)
            sx,sz = scene.beam_slopes[i]
            samples = []
            for distance in np.linspace(-2.65,2.70,count)*n:
                x,y,z = (origin+distance*direction).T
                ux,uz = x-y*sx,z-y*sz
                exposed = ((abs(ux-u*n)<rx*n)&(abs(uz-v*n)<rz*n)&
                           (y>entry*n)&(y<scene.receiver_depth))
                indices = np.flatnonzero(exposed)
                col = np.rint((ux[indices]-x0)*scene.light_step).astype(int)
                row = np.rint((z0-uz[indices])*scene.light_step).astype(int)
                active = self.source[i][row,col]>0.
                indices,row,col = indices[active],row[active],col[active]
                samples.append((scene.camera_depth(distance),indices,row,col,y[indices]))
            layers.append(samples)
        return yy,xx,layers,count

    def scatter(self, camera_depth, fields):
        yy,xx,layers,count = self.grid
        stop = camera_depth[yy,xx].ravel()
        rgb = np.zeros((*yy.shape,3),np.float32)
        for i,(samples,field) in enumerate(zip(layers,fields)):
            integral = np.zeros(stop.shape,dtype=np.float32)
            for view,indices,row,col,distance in samples:
                integral[indices] += (view<stop[indices])*field.at(row,col,distance)
            tint = self.tint if i==0 else self.sky
            scattered = ndimage.gaussian_filter(integral.reshape(yy.shape),.80)
            rgb += scattered[...,None]*tint*(1.12/count)
        haze = Image.fromarray(rgb.clip(0,255).astype(np.uint8))
        return np.asarray(haze.resize(self.scene.size,Image.Resampling.BILINEAR))

    def surface_light(self, rgb, normals, world):
        scene = self.scene
        light = np.zeros_like(rgb)
        for i,trace in enumerate(scene.ray_traces):
            scene.use_lamp(i)
            local = rotate(world,2,np.deg2rad(scene.beams[i]))
            coordinates = scene.light_coordinates(local)
            col,row = np.rint(coordinates[:,:2]).astype(int).T
            row,col = row.clip(0,scene.light_size-1),col.clip(0,scene.light_size-1)
            facing = np.clip(normals@self.surface_normals[i],0.,1.)
            incident = trace.at(row,col,coordinates[:,2],bias=.62)*facing
            tint = self.tint if i==0 else self.sky
            light += tint*np.minimum(incident[:,None],1.65)
        scene.use_lamp(0)
        return rgb*(.72+.26*np.minimum(light/225.,1.4)) + light*.14
