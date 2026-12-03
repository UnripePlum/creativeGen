"""Film the twelve-hour sequence through the cube's actual mesh."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

from clock_cubies import SEGMENTS
from clock_stage import rectangles
from corner_stage import Corner
from cube_raster import build_raster
from four_grid import CELLS, quarter
from search import rotate
from twelve_hours import HOURS, HORIZON, segment_planes, sky_gate, sky_exposure, sky_shape, turn_angles, verify_route, window
from twelve_hours_daylight import Daylight
from twelve_hours_room import RoomLighting
from twelve_hours_surface import box_mesh, rounded_cubies, solid_tabs
from twelve_hours_transport import ConnectedRoom


def cubie_surface(indices, n, gap):
    """Merge coplanar exposed voxel faces inside each independent cubie."""
    side = n//CELLS
    tags = indices//side
    parts, normals, cells = [], [], []
    for cell_tuple in np.ndindex(CELLS,CELLS,CELLS):
        cell = np.asarray(cell_tuple)
        local = indices[np.all(tags==cell,axis=1)]-cell*side
        solid = np.zeros((side,)*3,dtype=bool)
        solid[tuple(local.T)] = True
        assert solid.any()
        for axis in range(3):
            u,v = (axis+1)%3,(axis+2)%3
            layers = solid.transpose(axis,v,u)
            for i,section in enumerate(layers):
                for sign in (-1,1):
                    neighbor = i+sign
                    expose = section&~layers[neighbor] if 0<=neighbor<side else section
                    for u0,u1,v0,v1 in rectangles(expose):
                        face = np.zeros((4,3))
                        face[:,axis] = i+(sign>0)
                        face[:,u] = u0,u1,u1,u0
                        face[:,v] = v0,v0,v1,v1
                        face = face*(1-gap/side)+gap/2+cell*side-n/2
                        parts.append(face)
                        normal = np.zeros(3)
                        normal[axis] = sign
                        normals.append(normal)
                        cells.append(cell)
    return np.asarray(parts),np.asarray(normals),np.asarray(cells)


FACE_PALETTE = np.array(((38,107,202),(38,163,97),(211,60,57),(244,146,42),
                         (237,202,51),(233,231,219),(75,81,88)))


def surface_colors(faces,normals,n,gap,rounded=False):
    """Paint only the outer faces of the solved cube, with fixed polygon IDs."""
    axis=abs(normals).argmax(axis=1)
    direction=normals[np.arange(len(normals)),axis]
    coordinate=faces.mean(axis=1)[np.arange(len(faces)),axis]
    tolerance = .14 if rounded else 1.e-5
    outside=np.isclose(coordinate*direction,(n-gap)/2,rtol=0,atol=tolerance)
    colors=np.where(outside,axis*2+(direction>0),6)
    assert set(colors)==set(range(len(FACE_PALETTE)))
    return colors


class MachinedResin:
    """A satin cast surface with burnished edges on the independent pieces."""

    def __init__(self, scene, tags, gap):
        self.scene = scene
        self.side = scene.n / CELLS
        self.half_width = (self.side - gap) / 2
        self.centers = (tags + .5) * self.side - scene.n / 2
        flat_axis = np.argmax(np.abs(scene.normal), axis=1)
        self.plane_axes = np.column_stack(((flat_axis+1) % 3, (flat_axis+2) % 3))
        self.outer = scene.color != 6
        edges = scene.faces[:, 1:3] - scene.faces[:, :1]
        uv = np.take_along_axis(edges[self.outer], self.plane_axes[self.outer, None, :], axis=2)
        self.planar_inverse = np.linalg.pinv(uv)
        self.corners = scene.faces.reshape(-1, 3)
        rng = np.random.default_rng(244)
        self.grain = tuple(rng.standard_normal((size,) * 3).astype(np.float32) for size in (31, 137))

    def set_pose(self, faces):
        edges = faces[self.outer, 1:3] - faces[self.outer, :1]
        directions = self.planar_inverse @ edges
        self.tangents = np.zeros((len(faces),2,3))
        self.tangents[self.outer] = directions / np.linalg.norm(directions, axis=-1, keepdims=True).clip(1.e-8)

    def __call__(self, rgb, normal, world, projected, pixels, x, y, visibility):
        scene = self.scene
        face = pixels // 2
        triangles = scene.tri[pixels]
        corners = projected[triangles]
        a, b, c = np.moveaxis(corners[:, :, :2], 1, 0)
        ab, ac, delta = b-a, c-a, np.column_stack((x, y))-a
        area = ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0]
        u = (delta[:, 0]*ac[:, 1]-delta[:, 1]*ac[:, 0])/area
        v = (ab[:, 0]*delta[:, 1]-ab[:, 1]*delta[:, 0])/area
        weights = np.column_stack((1-u-v, u, v))
        if scene.lens_distance:
            weights *= 1-corners[:, :, 2]/scene.lens_distance
        weights /= weights.sum(axis=1, keepdims=True)
        # Use the rest pose and the actual triangle beneath the pixel, so
        # the grain and the band rotate with every separate piece.
        local = np.einsum("ni,nij->nj", weights, self.corners[triangles])
        coarseness, stipple = [
            ndimage.map_coordinates(field, (local.T/scene.n+.5)*(len(field)-1),
                                    order=1, mode="nearest")
            for field in self.grain
        ]
        across = np.take_along_axis(local-self.centers[face], self.plane_axes[face], axis=1)
        edge_distance = np.maximum(self.half_width - np.abs(across), 0.)
        seam = edge_distance.min(axis=1)
        outer = scene.color[face] != 6
        edge = np.exp(-seam/.40)*outer
        roll = np.maximum(1 - edge_distance/.97, 0.) * np.sign(across) * outer[:, None]
        bevel = np.einsum("ni,nij->nj", roll, self.tangents[face])
        normal = normal + .92*bevel
        normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-8)
        variety = 1 + .021*coarseness + .024*stipple
        pigment = rgb * (variety*(1-.46*edge)*np.where(outer, 1., .69))[:, None]

        focus = scene.focal_x*scene.right + scene.focal_z*scene.up
        eye = focus - scene.lens_distance*scene.forward - world
        eye /= np.linalg.norm(eye, axis=1, keepdims=True)
        reflection = 2*np.einsum("ni,ni->n", eye, normal)[:, None]*normal-eye
        key = np.array((.72, -.64, .27))
        fill = np.array((-.61, .71, .35))
        overhead = np.array((.59, .47, .65))
        broad = np.maximum(0, reflection @ key)
        bounce = np.maximum(0, reflection @ fill)
        top = np.maximum(0, reflection @ overhead)
        highlight = .30*broad**5 + .52*broad**19 + .36*bounce**9 + .63*top**20
        highlight *= (.78 + .22*visibility)*(1-.35*edge)*(1+.085*coarseness)
        rim = np.exp(-((seam-.69)/.31)**2)*outer*np.maximum(0, bevel @ [-.35, -.48, .80])
        return pigment + highlight[:, None]*[68, 65, 56] + rim[:, None]*[19, 18, 15]


class Theatre(Corner):
    wall_magnification = (1.15,1.0)
    wall_tints = ((212.,174.,117.),(177.,209.,225.))

    def __init__(self,n,faces,normals,colors,size,tilt,scale,segmented,restrict,wall,diffuse,filter_file,profile=None,
                 closed_room=False, connected_light=False, bare_wall=False):
        self.scale = scale
        self.segmented = segmented
        self.restrict = restrict
        self.diffuse = diffuse
        self.profile = profile
        self.closed_room = closed_room
        self.connected_light = connected_light
        self.bare_wall = bare_wall
        self.front_threshold = (profile or {}).get("front_threshold",.37)
        self.front_full = (profile or {}).get("front_full",.80)
        if connected_light:
            self.wall_magnification = (1.,1.)
            self.wall_relay = (None,None)
        elif profile and "wall_relay" in profile:
            matrix,shift=profile["wall_relay"]
            self.wall_relay=(None,(np.asarray(matrix),np.asarray(shift)))
        angles = np.broadcast_to(np.asarray(tilt),(2,2))
        self.beam_slopes = np.tan(np.deg2rad(angles))
        super().__init__(n,faces,normals,colors,size,90.,False,45.,10.,3.13 if closed_room else 2.20,
                         False,0.,0.,"limestone",wall,0.,tilt=tuple(angles[0]))
        self.penumbra = .066
        self.capture_light = True
        self.capture_bounds = True
        self.filter_weights = self.sky_weights = self.sky_warmth = None
        if filter_file:
            with np.load(filter_file) as filters:
                self.filter_weights=filters["weights"] if "weights" in filters else None
                self.sky_weights=filters["sky_weights"] if "sky_weights" in filters else None
                self.sky_warmth=filters["sky_warmth"] if "sky_warmth" in filters else None

    def use_lamp(self,index):
        super().use_lamp(index)
        self.light_slope = self.beam_slopes[index]

    def beam_haze(self, camera_depth, light_maps):
        if self.closed_room:
            return self.daylight.scatter(camera_depth,light_maps)
        if getattr(self,"daylight",None) is not None:
            return self.daylight.scatter(camera_depth,light_maps[0])
        return super().beam_haze(camera_depth,light_maps)

    def render(self, faces, normals, audit=True, store_light=False):
        if hasattr(self, "satin_finish"):
            self.satin_finish.set_pose(faces)
        return super().render(faces, normals, audit=audit, store_light=store_light)

    def wall_shadow_response(self, occluded, index):
        if index:
            profile=self.profile or {}
            blur=profile.get("screen_blur",.23)
            cutoff=profile.get("screen_cutoff",.75)
            shadow=ndimage.gaussian_filter(occluded.astype(np.float32),blur*self.light_step,truncate=2.5)
            shadow=np.clip(shadow/cutoff,0.,1.)
            transmitted=1.-shadow
            if self.sky_weights is not None:
                transmitted*=self.sky_weights
            if profile.get("receiver_diffusion"):
                transmitted=ndimage.gaussian_filter(transmitted,profile["receiver_diffusion"]*self.light_step,
                                                    truncate=2.5)
            if "sky_levels" in profile:
                low,high=profile["sky_levels"]
                transmitted=np.clip((transmitted-low)/(high-low),0.,1.)
                transmitted=transmitted**2*(3.-2.*transmitted)
            return 1.-transmitted
        if not self.diffuse:
            return super().wall_shadow_response(occluded,index)
        shade = np.ones(occluded.shape,dtype=np.float32)
        for indices,flux in zip(self.segment_indices(),self.front_flux(~occluded)):
            effective = np.clip((flux-self.front_threshold)/(self.front_full-self.front_threshold),0.,1.)
            shade.ravel()[indices] = 1.-effective**1.6
        return shade

    def projection_tint(self,index,rows,cols):
        if getattr(self,"daylight",None) is not None:
            return self.daylight.sky if index else self.daylight.tint
        if index==1 and self.profile and "sky_tint" in self.profile:
            return np.asarray(self.profile["sky_tint"])
        if index!=1 or self.sky_warmth is None:
            return super().projection_tint(index,rows,cols)
        warm=self.sky_warmth[rows,cols,None]
        return (1.-warm)*np.array((167.,204.,232.))+warm*np.array((232.,187.,106.))

    def segment_indices(self):
        if not hasattr(self,"front_segments"):
            u=np.arange(self.light_size)/self.light_step
            x0,z0=self.light_origin
            x,z=np.meshgrid((x0+u)/self.n,(z0-u)/self.n)
            self.front_segments=[np.flatnonzero(part) for part in segment_planes(x,z,self.scale)]
        return self.front_segments

    def front_flux(self,transmitted):
        values=transmitted.ravel()
        indices=self.segment_indices()
        if self.filter_weights is None:
            return np.asarray([values[inside].mean() for inside in indices])
        return np.asarray([np.average(values[inside],weights=self.filter_weights.ravel()[inside])
                           for inside in indices])

    def light_window(self,xy,index):
        x,z = np.moveaxis(xy/self.n,-1,0)
        if self.connected_light:
            # Sample the receiver at the straight optical coordinates. A
            # small border also catches the local finish's scattered light.
            _,u,v,rx,rz = ConnectedRoom.ports[index]
            return ((abs(x-u)<rx+.018)&(abs(z-v)<rz+.018)).astype(float)
        if not self.segmented:
            return window(x,z,index).astype(float)
        if index==0:
            return segment_planes(x,z,self.scale).any(axis=0).astype(float)
        if self.restrict:
            return sky_exposure(-x,z,self.scale,self.profile).astype(float)
        return sky_gate(x,z,self.scale).astype(float)

    def wall_point(self,x,z,index):
        local=self.to_wall(np.array((x*self.n,z*self.n)),index)
        origin = np.array((local[0],self.receiver_depth,local[1]))
        origin[[0,2]] += self.receiver_depth*self.beam_slopes[index]
        point = rotate(origin[None],2,-self.beams[index]*np.pi/180)
        return tuple(self.view_coordinates(point)[0,:2])

    def prepare_canvas(self):
        self.floor=-.74*self.n
        if self.closed_room:
            self.floor=-1.66*self.n
            self.focal_z=-.22*self.n
        super().prepare_canvas()
        if self.connected_light and self.bare_wall:
            return
        image = Image.fromarray(self.background.clip(0,255).astype("uint8"))
        draw = ImageDraw.Draw(image)
        for a,b,z,color in ((-.40,.40,HORIZON,(111,127,127)),
                           (-.28,.29,HORIZON-.039,(70,86,89)),
                           (-.15,.18,HORIZON-.068,(67,82,87))):
            draw.line((self.wall_point(a,z,1),self.wall_point(b,z,1)),fill=color,
                      width=max(1,round(self.height/450)))
        self.background = np.asarray(image,dtype=np.float32)


def act(faces,normals,tags,group,phase):
    moved,directions = faces.copy(),normals.copy()
    for (axis,layer,_),theta in zip(group,turn_angles(group,phase)):
        active = tags[:,axis]==layer
        moved[active] = rotate(faces[active].reshape(-1,3),axis,theta).reshape(-1,4,3)
        directions[active] = rotate(normals[active],axis,theta)
    return moved,directions


def wall_readings(scene,goals,hour,n):
    samples = goals.shape[-1]
    coord = ((np.arange(samples)+.5)/samples-.5)*n
    x0,z0 = scene.light_origin
    cols = np.rint((coord-x0)*scene.light_step).astype(int)
    rows = np.rint((z0+coord)*scene.light_step).astype(int)
    x,z = np.meshgrid(coord/n,-coord/n)
    windows = [scene.light_window(np.stack((x,z),axis=-1)*n,k)>.5 for k in range(2)]
    if scene.connected_light:
        actual = np.stack([(field.plane(scene.receiver_depth)>0.)[np.ix_(rows,cols)]
                           for field in scene.ray_traces])
    else:
        actual = np.stack([(depth>=scene.receiver_depth)[np.ix_(rows,cols)]&mask
                           for depth,mask in zip(scene.light_rasters,windows)])
    iou = (actual&goals).sum(axis=(1,2))/np.maximum(1,(actual|goals).sum(axis=(1,2)))
    reading = dict(hour=int(hour),iou=iou.tolist(),visibility=scene.visible_projection.copy(),
                   coverage=scene.projection_coverage.copy())
    if scene.segmented:
        transmitted = scene.light_rasters[0]>=scene.receiver_depth
        if scene.connected_light:
            transport, fills = scene.daylight.readings(scene.ray_traces)
            reading["ray_transport"] = transport
        else:
            fills = scene.front_flux(transmitted)
        desired=np.asarray([c in SEGMENTS[int(d)] for d in f"{hour:02d}" for c in "abcdefg"])
        # Decode every illuminated stroke, including invalid numeric patterns.
        lit = fills > max(.53,scene.front_threshold)
        words=["".join(c for c,on in zip("abcdefg",digit) if on) for digit in lit.reshape(2,7)]
        numbers={word:str(i) for i,word in enumerate(SEGMENTS)}
        numbers["bcefg"]="H"
        reading.update(digits="".join(numbers.get(word,"?") for word in words),
                       segments=fills.round(3).tolist(),
                       extra_segments=np.flatnonzero(lit&~desired).tolist(),
                       missing_segments=np.flatnonzero(desired&~lit).tolist())
    return reading,actual


def board(path,photos,transitions=None):
    w,h = 345,194
    contact = Image.new("RGB",(3*(w+5)+5,4*(h+5)+5),(17,21,25))
    for i,image in enumerate(photos):
        contact.paste(image.resize((w,h),Image.Resampling.LANCZOS),((w+5)*(i%3)+5,(h+5)*(i//3)+5))
    contact.save(path,quality=94)
    if transitions is not None:
        board(path.with_name("transitions.jpg"),transitions)


def render(args):
    info=json.loads((args.study/"study.json").read_bytes())
    selected=info["selected"]
    n,route=info["n"],selected["route"]
    assert verify_route(route)==12
    with np.load(args.study/"cube.npz") as saved:
        indices,goals=saved["indices"],saved["goals"]
        tabs=saved["tabs"] if "tabs" in saved else ()
        micro=saved["micro_baffles"] if "micro_baffles" in saved else ()
        baffles=tuple(saved[key] for key in ("baffle_faces","baffle_normals","baffle_tags")) if "baffle_faces" in saved else ()
    if args.rounding:
        faces,normals,tags=rounded_cubies(indices,n,args.gap,args.rounding,args.stock)
        if len(tabs):
            faces,normals,tags=(np.concatenate(group) for group in zip(
                (faces,normals,tags),solid_tabs(tabs,indices,n,args.gap)))
        if len(micro):
            cells=np.floor((micro.mean(axis=1)+n/2)/(n//CELLS)).astype(int)
            faces,normals,tags=(np.concatenate(group) for group in zip(
                (faces,normals,tags),box_mesh(micro,cells)))
        if baffles:
            faces,normals,tags=(np.concatenate(group) for group in zip((faces,normals,tags),baffles))
    else:
        faces,normals,tags=cubie_surface(indices,n,args.gap)
    palette=surface_colors(faces,normals,n,args.gap,bool(args.rounding)) if args.face_colors else np.array((0,2,1,0))[tags[:,1]]
    scene=Theatre(n,faces,normals,palette,tuple(args.size),selected["tilt"],
                  selected["scale"],info["segmented"],args.restrict,args.wall,args.diffuse,args.filter,
                  info.get("sky_profile"),closed_room=args.closed_room,connected_light=args.connected_light,
                  bare_wall=args.bare_wall)
    if args.face_colors:
        scene.satin_palette=FACE_PALETTE
    if args.resin:
        scene.satin_finish = MachinedResin(scene, tags, args.gap)
    if args.raster is not None:
        scene.rasterize = build_raster(args.raster)
    if args.closed_room:
        if args.connected_light:
            scene.daylight = ConnectedRoom(scene,bare_wall=args.bare_wall,clear_inlets=args.clear_inlets)
        else:
            scene.daylight = RoomLighting(scene)
        if args.connected_light:
            scene.light_transport = scene.daylight
        scene.haze = 1.
    elif args.celestial_light:
        scene.daylight = Daylight(scene)
        scene.haze = 1.
    args.output.mkdir(parents=True,exist_ok=True)
    samples=[]
    keyframes=[]
    transitions=[]
    all_casts=[]
    source_front=[]
    source_sky=[]
    expected_sky=[]
    if args.calibrate:
        u=np.arange(scene.light_size)/scene.light_step
        x0,z0=scene.light_origin
        sky_x,sky_z=np.meshgrid((x0+u)/n,(z0-u)/n)
    margins=[]
    state_faces,state_normals,state_tags=faces,normals,tags
    frames=0
    closing_error=None
    encoder=None
    holds = [args.hold]*len(HOURS)
    if args.closed_room:
        holds[0] += 20
    if args.noon_cloud:
        holds[HOURS.index(12)] += 48
    if args.movie:
        destination=args.output/"twelve-hours.mp4"
        encoder=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
            "-video_size",f"{args.size[0]}x{args.size[1]}","-framerate","24","-i","-","-an",
            "-c:v","libx264","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(destination)],
            stdin=subprocess.PIPE)
    try:
        for i,(hour,group) in enumerate(zip(HOURS,route)):
            if args.celestial_light or args.closed_room:
                scene.daylight.set_time(float(i))
            if args.lighting:
                scene.wall_tints = ((210.,177.,132.),(212.,183.,124.) if i<=6 else (155.,196.,225.))
            key=scene.render(state_faces,state_normals,audit=True)
            keyframes.append(key)
            margins.append(scene.subject_margin)
            reading,actual=wall_readings(scene,goals[i*2:i*2+2],hour,n)
            if args.connected_light and hour==12:
                paths = scene.daylight.example_paths(scene.ray_traces)
                (args.output/"noon-rays.json").write_text(json.dumps(paths,indent=2),encoding="utf-8")
            samples.append(reading)
            all_casts.append(actual)
            if args.calibrate:
                source_front.append(scene.light_rasters[0]>=scene.receiver_depth)
                source_sky.append(scene.light_rasters[1]>=scene.receiver_depth)
                expected_sky.append(sky_shape(-sky_x,sky_z,i,selected["scale"],scene.profile))
            key.save(args.output/f"{i:02d}-{hour:02d}.jpg",quality=94)
            print(reading,flush=True)
            cloud = None
            if args.noon_cloud and hour == 12:
                scene.daylight.set_time(float(i),transmission=.24)
                cloud = scene.render(state_faces,state_normals,audit=False)
                cloud.save(args.output/"noon-cloud.jpg",quality=94)
                scene.daylight.set_time(float(i))
            if encoder is not None:
                if cloud is None:
                    encoder.stdin.write(key.tobytes()*holds[i])
                else:
                    for phase in np.linspace(0.,1.,holds[i]):
                        strength = float(np.sin(np.pi*phase)**4)
                        encoder.stdin.write(Image.blend(key,cloud,strength).tobytes())
                frames += holds[i]
                phases = np.arange(1,args.move+1)/(args.move+1)
            else:
                phases = () if args.only_stops else (.5,)
            for phase in phases:
                if args.celestial_light or args.closed_room:
                    scene.daylight.set_time(i+phase)
                travel=np.clip((phase-.13)/.74,0.,1.) if args.lighting else phase
                if scene.profile:
                    travel+=scene.profile.get("mid_ease",0.)*np.sin(2*np.pi*travel)
                moved,directions=act(state_faces,state_normals,state_tags,group,travel)
                if args.lighting:
                    edge=min(phase,1.-phase)
                    shutter=1.-np.clip(edge/.133,0.,1.)
                    shutter=shutter*shutter*(3.-2.*shutter)
                    side=(212.,183.,124.) if i<=6 else (155.,196.,225.)
                    scene.wall_tints=tuple(np.asarray(tone)*factor for tone,factor in
                        (((210.,177.,132.),shutter),(side,.10+.90*(1.-np.clip(edge/.19,0.,1.))**2)))
                frame=scene.render(moved,directions,audit=False)
                margins.append(scene.subject_margin)
                if encoder is not None:
                    encoder.stdin.write(frame.tobytes())
                    frames += 1
                if abs(phase-.5)<1.e-8:
                    transitions.append(frame)
            state_faces,state_normals=act(state_faces,state_normals,state_tags,group,1.)
            state_tags=quarter(state_tags,CELLS,group)
        np.testing.assert_allclose(state_faces,faces,atol=1.e-8)
        np.testing.assert_allclose(state_normals,normals,atol=1.e-8)
        np.testing.assert_array_equal(state_tags,tags)
        if args.close_hold:
            if args.celestial_light or args.closed_room:
                scene.daylight.set_time(float(len(HOURS)))
            if args.lighting:
                scene.wall_tints=((210.,177.,132.),(212.,183.,124.))
            closing=scene.render(state_faces,state_normals,audit=False)
            closing.save(args.output/"return-06.jpg",quality=94)
            closing_error=float(np.abs(np.asarray(closing,dtype=np.int16)-
                                       np.asarray(keyframes[0],dtype=np.int16)).mean())
            assert closing_error<.20
            if encoder is not None:
                encoder.stdin.write(closing.tobytes()*args.close_hold)
                frames+=args.close_hold
    finally:
        if encoder is not None:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoding failed")
    if args.movie:
        subprocess.run(["ffmpeg","-v","error","-i",str(destination),"-f","null","-"],check=True)
    board(args.output/"stops.jpg",keyframes,transitions if len(transitions)==12 else None)
    np.savez_compressed(args.output/"actual-rays.npz",casts=np.concatenate(all_casts))
    if args.calibrate:
        np.savez_compressed(args.output/"calibration.npz",transmitted=np.stack(source_front),
                            indices=np.concatenate(scene.segment_indices()),
                            sky_transmitted=np.stack(source_sky),sky_expected=np.stack(expected_sky),
                            counts=[len(part) for part in scene.segment_indices()])
    payload=dict(samples=samples,frames=frames,cubies=64,faces=len(faces),closure=True,
        min_cube_margin=min(margins),hold=args.hold,move=args.move,
        face_colors=args.face_colors,resin=args.resin,rounding=args.rounding,stock=args.stock,
        celestial_light=args.celestial_light,closed_room=args.closed_room,noon_cloud=args.noon_cloud,holds=holds,
        connected_light=args.connected_light,bare_wall=args.bare_wall,clear_inlets=args.clear_inlets,
        close_hold=args.close_hold,closing_error=closing_error,axes=sorted(
        {g[0][0] for g in route if len(g)<CELLS or len({move[2] for move in g})>1}))
    (args.output/"verification.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--size",type=int,nargs=2,default=(960,540))
    parser.add_argument("--gap",type=float,default=.10)
    parser.add_argument("--hold",type=int,default=13)
    parser.add_argument("--move",type=int,default=13)
    parser.add_argument("--movie",action="store_true")
    parser.add_argument("--face-colors",action="store_true")
    parser.add_argument("--resin",action="store_true",help="Render a textured satin surface on the colored cube")
    parser.add_argument("--rounding",type=float,default=0.,
                        help="Round the cubie cutouts by this many voxel widths")
    parser.add_argument("--stock",type=float,default=0.,
                        help="Retain this much extra material at the rounded cutouts")
    parser.add_argument("--close-hold",type=int,default=0)
    parser.add_argument("--lighting",action="store_true")
    parser.add_argument("--celestial-light",action="store_true",help="Illuminate the cube with a continuous sun-to-moon cycle")
    parser.add_argument("--closed-room",action="store_true",help="Stage two shared-sky light paths in an occupied room")
    parser.add_argument("--noon-cloud",action="store_true",help="Let a cloud dim both beams during the noon hold")
    parser.add_argument("--connected-light",action="store_true",help="Use one traced light field from each inlet to its wall")
    parser.add_argument("--bare-wall",action="store_true",help="Show direct irradiance on the wall without a diffuser")
    parser.add_argument("--clear-inlets",action="store_true",help="Illuminate the full inlet without the fixed optical masks")
    parser.add_argument("--restrict",action="store_true")
    parser.add_argument("--diffuse",action="store_true")
    parser.add_argument("--calibrate",action="store_true")
    parser.add_argument("--only-stops",action="store_true")
    parser.add_argument("--filter",type=Path)
    parser.add_argument("--wall",type=float,default=1.70)
    parser.add_argument("--raster",type=Path)
    args = parser.parse_args()
    if args.resin and not args.face_colors:
        parser.error("--resin requires --face-colors")
    if sum((args.lighting,args.celestial_light,args.closed_room))>1:
        parser.error("Choose one lighting mode")
    if args.noon_cloud and not args.closed_room:
        parser.error("--noon-cloud requires --closed-room")
    if args.connected_light and not args.closed_room:
        parser.error("--connected-light requires --closed-room")
    if args.bare_wall and not args.connected_light:
        parser.error("--bare-wall requires --connected-light")
    if args.clear_inlets and not args.bare_wall:
        parser.error("--clear-inlets requires --bare-wall")
    if not np.isfinite(args.rounding) or args.rounding < 0:
        parser.error("--rounding must be finite and nonnegative")
    if not np.isfinite(args.stock):
        parser.error("--stock must be finite")
    render(args)
