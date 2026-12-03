"""The inhabited room below the two fixed light outlets."""

import numpy as np
from PIL import Image

from search import rotate
from twelve_hours_daylight import Daylight, NUMERIC_LIGHT, STRENGTH, WARMTH, cycle


class RoomSet:
    def __init__(self):
        self.triangles = []
        self.colors = []
        self.key = np.array((.32,-.51,.79))

    def surface(self, vertices, rgb):
        vertices = np.asarray(vertices)
        for i in range(1,len(vertices)-1):
            tri = vertices[[0,i,i+1]]
            normal = np.cross(tri[1]-tri[0],tri[2]-tri[0])
            length = np.linalg.norm(normal)
            if length < 1.e-9:
                continue
            normal /= length
            light = .50 + .50*abs(normal@self.key)
            self.triangles.append(tri)
            self.colors.append(np.asarray(rgb)*light)

    def bands(self, transform, levels, center, rgb, sides=20):
        angles = np.arange(sides)*2*np.pi/sides
        rings = [transform(np.column_stack((center[0]+a*np.cos(angles),
            center[1]+b*np.sin(angles), np.full(sides,z)))) for z,a,b in levels]
        for low,high in zip(rings,rings[1:]):
            for j in range(sides):
                k = (j+1)%sides
                self.surface([low[j],low[k],high[k],high[j]],rgb)

    def ellipse(self, transform, center, radius, rgb, start=-np.pi/2, end=np.pi/2):
        x,y,z = center
        a,b,c = radius
        angles = np.linspace(start,end,15)
        self.bands(transform,[(z+c*np.sin(t),a*np.cos(t),b*np.cos(t)) for t in angles],(x,y),rgb)

    def person(self, origin, height, coat, hair):
        """The camera sees the shoulders and back of the head as they face the walls."""
        origin = np.asarray(origin,dtype=float)
        toward = -origin[:2]
        toward /= np.linalg.norm(toward)
        across = np.array((toward[1],-toward[0]))
        def place(points):
            result = np.empty_like(points)
            result[:,:2] = origin[:2] + height*(points[:,0,None]*across+points[:,1,None]*toward)
            result[:,2] = origin[2]+height*points[:,2]
            return result

        skin = (97,69,55)
        for k,offset in enumerate((-.070,.070)):
            depth = (-.032,.028)[k]
            self.bands(place,[(.061,.037,.045),(.15,.041,.045),(.32,.053,.058),(.50,.064,.064)],
                       (offset,depth),(39,45,49))
            self.ellipse(place,(offset,depth+.026,.041),(.044,.073,.037),(34,32,31))
        self.bands(place,[(.41,.112,.065),(.49,.119,.075),(.62,.107,.079),(.71,.137,.067),
                          (.77,.115,.048),(.80,.058,.042),(.81,0.,0.)],(0.,0.),coat)
        for side in (-1,1):
            def arm(points):
                shift = .135 + (.66-points[:,2])*.092
                return place(points+np.c_[side*shift, .025*(.69-points[:,2]), np.zeros(len(points))])
            self.bands(arm,[(.43,.033,.035),(.54,.038,.042),(.67,.046,.053),
                             (.72,.037,.043),(.755,0.,0.)],(0.,0.),coat)
            self.ellipse(place,(side*.158,.012,.406),(.031,.027,.058),skin)
        self.ellipse(place,(0.,.018,.818),(.040,.039,.070),skin)
        self.ellipse(place,(0.,.021,.903),(.061,.059,.086),skin)
        self.ellipse(place,(0.,.007,.911),(.066,.059,.089),hair,start=-.95)

    def raster(self,scene):
        faces = np.asarray(self.triangles)
        points = faces.reshape(-1,3)*scene.n
        screen = scene.view_coordinates(points)
        tri = np.arange(len(points),dtype=np.int32).reshape(-1,3)
        depth,index = scene.rasterize(screen,tri,scene.width,scene.height)
        inside = depth < scene.canvas_depth
        scene.background[inside] = np.asarray(self.colors)[index[inside]]
        scene.canvas_depth[inside] = depth[inside]
        return inside


class RoomLighting(Daylight):
    """Trace both light paths from fixed apertures fed by the same roof inlet."""

    ports = [
        # Axis depth, optical horizontal/z center, and horizontal/z radius.
        (-2.26,0.,0.,.319,.229),
        (-2.11,0.,.18,.365,.296),
    ]

    def __init__(self,scene):
        self.scene = scene
        architecture = RoomSet()
        for i,(depth,u,v,rx,rz) in enumerate(self.ports):
            sx,sz = scene.beam_slopes[i]
            x,z = sx*depth+u,sz*depth+v
            yaw = -np.deg2rad(scene.beams[i])

            def surface(a,rgb):
                architecture.surface(rotate(np.asarray(a),2,yaw),rgb)

            def panel(a,b,c,d,offset,rgb):
                surface(((x+a,depth+offset,z+c),(x+b,depth+offset,z+c),
                         (x+b,depth+offset,z+d),(x+a,depth+offset,z+d)),rgb)

            def side(a,c,d,start,end,rgb):
                surface(((x+a,depth+start,z+c),(x+a,depth+end,z+c),
                         (x+a,depth+end,z+d),(x+a,depth+start,z+d)),rgb)

            def ledge(a,b,c,start,end,rgb):
                surface(((x+a,depth+start,z+c),(x+b,depth+start,z+c),
                         (x+b,depth+end,z+c),(x+a,depth+end,z+c)),rgb)

            # The shaft disappears into the service recess. The light exits
            # through an angled hood with an open center.
            start,end = -.155,.018
            duct_top = 1.91-z
            panel(-.175,.175,rz+.018,duct_top,start,(39,46,51))
            side(-.175,rz+.018,duct_top,start,end,(36,42,46))
            side(.175,rz+.018,duct_top,start,end,(53,58,57))
            panel(-.175,.175,rz+.065,duct_top,end,(44,48,46))
            panel(-.187,.187,rz+.082,rz+.122,start-.006,(69,71,67))
            # Four return walls and a narrow steel lip delineate the light outlet.
            for a,b,c,d in ((-rx-.095,-rx,-rz-.075,rz+.075),
                            (rx,rx+.095,-rz-.075,rz+.075),
                            (-rx,rx,-rz-.075,-rz),( -rx,rx,rz,rz+.075)):
                panel(a,b,c,d,0.,(41,46,48))
            side(-rx-.095,-rz-.075,rz+.075,start,0.,(47,51,52))
            side(rx+.095,-rz-.075,rz+.075,start,0.,(51,56,55))
            ledge(-rx-.095,rx+.095,rz+.075,start,0.,(55,58,55))
            ledge(-rx-.095,rx+.095,-rz-.075,start,0.,(35,38,40))
            for a,b,c,d in ((-rx-.023,-rx,-rz,rz), (rx,rx+.023,-rz,rz),
                            (-rx,rx,-rz-.023,-rz),(-rx,rx,rz,rz+.023)):
                panel(a,b,c,d,-.012,(94,96,88))

        # The open fourth wall is the camera viewpoint. The upper lintels and
        # the darker service recess establish a room rather than a freestanding stage.
        far = scene.receiver_depth/scene.n-.015
        for y0,y1,rgb in ((.966,1.04,(50,53,52)), (1.04,1.60,(27,32,35))):
            span = (-2.8,far)
            architecture.surface([(span[0],far,y0),(span[1],far,y0),
                                  (span[1],far,y1),(span[0],far,y1)],rgb)
            architecture.surface([(far,span[0],y0),(far,span[1],y0),
                                  (far,span[1],y1),(far,span[0],y1)],rgb)
        ground = scene.floor/scene.n
        people = [
            ((-1.53,.22,ground),.99,(52,65,73),(32,29,27)),
            ((.54,-1.78,ground),.95,(68,53,47),(36,29,27)),
        ]
        for origin,height,coat,hair in people:
            architecture.person(origin,height,coat,hair)
        self.architecture = np.asarray(architecture.triangles)
        self.architecture_visible = architecture.raster(scene)
        self.original_background = scene.background.copy()
        self.grid = self.prepare_beam()
        self.set_time(0.)

    def prepare_beam(self):
        scene = self.scene
        yy,xx = np.mgrid[2:scene.height:4,2:scene.width:4]
        screen,sight = self.camera_rays(xx,yy)
        n = scene.n
        x0,z0 = scene.light_origin
        layers = []
        count = 65
        for i,(depth,u,v,rx,rz) in enumerate(self.ports):
            angle = np.deg2rad(scene.beams[i])
            origin, direction = rotate(screen,2,angle),rotate(sight,2,angle)
            sx,sz = scene.beam_slopes[i]
            samples=[]
            for distance in np.linspace(-2.65,2.7,count)*n:
                x,y,z = (origin+distance*direction).T
                ux,uz = x-y*sx,z-y*sz
                radius = np.hypot((ux-u*n)/(rx*n),(uz-v*n)/(rz*n))
                exposed = (radius<1.)&(y>depth*n)&(y<scene.receiver_depth)
                indices = np.flatnonzero(exposed)
                col = np.rint((ux[indices]-x0)*scene.light_step).astype(int)
                row = np.rint((z0-uz[indices])*scene.light_step).astype(int)
                edge = np.clip((1.-radius[indices])/.29,0.,1.)
                density = edge*(.6+.4*edge)
                samples.append((scene.camera_depth(distance),indices,row,col,y[indices],density))
            layers.append(samples)
        return yy,xx,layers,count

    def set_time(self,time,transmission=1.):
        scene = self.scene
        warm = cycle(WARMTH,time)
        self.tint = cycle(NUMERIC_LIGHT,time)*transmission
        self.power = cycle(STRENGTH,time)
        self.sky = (warm*np.array((223.,215.,192.))+(1.-warm)*np.array((190.,215.,233.)))*transmission
        grade = warm*np.array((1.03,.99,.89))+(1.-warm)*np.array((.64,.78,1.08))
        scene.background = self.original_background * grade * (.73+.27*transmission)
        scene.satin_light_color = self.tint/max(self.tint.max(),1.)
        scene.satin_light_strength = self.power*transmission

    def scatter(self,camera_depth,light_maps):
        scene = self.scene
        yy,xx,layers,count = self.grid
        stop = camera_depth[yy,xx].ravel()
        rgb = np.zeros((*yy.shape,3),np.float32)
        for i,(samples,light) in enumerate(zip(layers,light_maps)):
            radiance = np.zeros(stop.shape,dtype=np.float32)
            for view_depth,indices,row,col,depth,density in samples:
                reaches = (view_depth<stop[indices])&(light[row,col]>=depth)
                radiance[indices] += reaches*density
            rgb += radiance.reshape(yy.shape)[...,None]*(self.tint if i==0 else self.sky)*(1.62*self.power/count)
        haze = Image.fromarray(rgb.clip(0,255).astype(np.uint8))
        return np.asarray(haze.resize(scene.size,Image.Resampling.BILINEAR))
