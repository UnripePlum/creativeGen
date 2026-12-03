"""Render the opaque three-layer cube and its computed wall in one orthographic camera."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from eclipse_study import DEFAULT_DESIGN, Design, LAYER_INTERVALS, OpticalWall, cross_section

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'09-layer-shadows'))
from render import e04
from search import rotate


SIZE = (1080, 660)
WALL_Y = -5.


class Camera:
    def __init__(self):
        yaw, pitch = np.deg2rad((42., 16.))
        self.right = np.array((np.cos(yaw), -np.sin(yaw), 0.))
        self.forward = np.array((-np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch),
                                 -np.sin(pitch)))
        self.up = np.cross(self.forward, self.right)
        self.basis = np.stack((self.right, self.up, self.forward), axis=1)
        self.scale = 118
        self.center = (1.58, .15)

    def view(self, points):
        coordinates = np.asarray(points) @ self.basis
        coordinates[..., 0] = SIZE[0]/2 + self.scale*(coordinates[..., 0]-self.center[0])
        coordinates[..., 1] = SIZE[1]/2 - self.scale*(coordinates[..., 1]-self.center[1])
        return coordinates

    def texture(self, stage, picture):
        width, height = picture.size
        viewport = stage.span/height
        center_x, center_z = stage.center
        base = np.array([center_x+(0.5-width/2)*viewport, WALL_Y,
                         center_z-(0.5-height/2)*viewport])
        corners = self.view([base, base+(viewport,0,0), base+(0,0,-viewport)])[:, :2]
        translation = corners[0]
        matrix = np.column_stack((corners[1]-translation,corners[2]-translation,translation))
        inverse = np.linalg.inv(np.vstack((matrix,(0,0,1))))
        return np.asarray(picture.transform(SIZE, Image.Transform.AFFINE, inverse[:2].ravel(),
                                            Image.Resampling.BICUBIC,
                                            fillcolor=(14,18,25))).copy()

    def raster(self, faces):
        quads = np.arange(len(faces)*4, dtype=np.int32).reshape(-1,4)
        triangles = quads[:,((0,1,2),(0,2,3))].reshape(-1,3)
        points = self.view(faces.reshape(-1,3))
        result = np.full((SIZE[1],SIZE[0]), np.inf, dtype=float)
        owner = np.full(result.shape, -1, dtype=np.int32)
        for start in range(0, len(triangles), 64):
            depth, which = e04.rasterize(points, triangles[start:start+64], *SIZE)
            winning = depth<result
            result[winning] = depth[winning]
            owner[winning] = (which[winning]+start)//2
        return result, owner


def edges(block):
    """Return half-open ranges of consecutive occupied tiles in one row."""
    endpoints = np.flatnonzero(np.diff(np.r_[False, block, False]))
    return endpoints.reshape(-1,2)


def section_faces(index, moon, design, grid=112):
    layer_min, layer_max = LAYER_INTERVALS[index]
    bounds = np.linspace(-1.5, 1.5, grid+1)
    cent = (bounds[:-1]+bounds[1:])/2
    u, v = np.meshgrid(cent, cent)
    solid = cross_section(u, v, index, moon, design)
    faces = []
    normals = []

    def append(quad, outward):
        faces.append(quad)
        normals.append(outward)

    for row, strip in enumerate(solid):
        z, zz = bounds[row:row+2]
        for a, b in edges(strip):
            x, xx = bounds[[a,b]]
            for y, sign in ((layer_min,-1),(layer_max,1)):
                append(((x,y,z),(xx,y,z),(xx,y,zz),(x,y,zz)),(0,sign,0))
            append(((x,layer_min,z),(x,layer_max,z),(x,layer_max,zz),(x,layer_min,zz)),(-1,0,0))
            append(((xx,layer_min,z),(xx,layer_max,z),(xx,layer_max,zz),(xx,layer_min,zz)),(1,0,0))
        lower = solid[row-1] if row else np.zeros(grid,bool)
        upper = solid[row+1] if row<grid-1 else np.zeros(grid,bool)
        for prior, z_edge, sign in ((lower,z,-1),(upper,zz,1)):
            for a, b in edges(strip&~prior):
                x, xx = bounds[[a,b]]
                append(((x,layer_min,z_edge),(xx,layer_min,z_edge),
                        (xx,layer_max,z_edge),(x,layer_max,z_edge)),(0,0,sign))
    return np.asarray(faces), np.asarray(normals,dtype=float)


def mechanical_section(moon, design, output):
    """Display the actual solid rotor input in profile, where its construction is visible."""
    size = 429
    axis = (np.arange(size)+.5)*3.4/size-1.7
    x,z = np.meshgrid(axis,axis[::-1])
    image = Image.new('RGB',(size,size),'#131820')
    image.paste('#88a8ab', (0,0,size,size), Image.fromarray(cross_section(x,z,1,moon,design)))
    projected = np.hypot(x-design.orbit,z) <= design.sun
    draw = ImageDraw.Draw(image)
    yy,xx = np.nonzero(projected)
    draw.ellipse((xx.min(),yy.min(),xx.max(),yy.max()),outline='#edb972',width=2)
    image.save(output,quality=96)


def proof(moon, design, angles, out):
    out.mkdir(parents=True,exist_ok=True)
    stage = OpticalWall(moon, span=3.4, design=design)
    camera = Camera()
    mesh = [section_faces(index, moon, design) for index in range(3)]
    fixed = [camera.raster(mesh[index][0]) for index in (0,2)]
    tints = ((126,144,150),(200,140,88),(120,150,153))
    light = np.array((.25,.60,.76))
    views = []
    for angle in angles:
        shot = camera.texture(stage, stage.image(stage.opening(angle)))
        radial = np.deg2rad(angle)
        rotor, rotor_normals = mesh[1]
        face = rotate(rotor.reshape(-1,3),1,radial).reshape(rotor.shape)
        turn_depth = camera.raster(face)
        shards = (fixed[0],turn_depth,fixed[1])
        z_buffer = np.full(SIZE[::-1], np.inf)
        for i, (at_depth, triangle) in enumerate(shards):
            near = at_depth<z_buffer
            normals = rotate(rotor_normals,1,radial) if i==1 else mesh[i][1]
            rate = .32+.64*np.maximum(0,normals@light)
            shade = np.rint(rate[:,None]*tints[i]+(9,11,16)).clip(0,255).astype(np.uint8)
            shot[near] = shade[triangle[near]]
            z_buffer[near] = at_depth[near]
        frame = Image.fromarray(shot)
        frame.save(out/f'wall-and-cube-{angle:03.0f}.jpg',quality=96)
        views.append(frame.resize((540,330),Image.Resampling.LANCZOS))
    sheet = Image.new('RGB',(1080,330*((len(views)+1)//2)),'#131820')
    for i, frame in enumerate(views):
        sheet.paste(frame, (i%2*540,i//2*330))
    sheet.save(out/'mechanism-and-phases.jpg',quality=95)
    mechanical_section(moon, design, out/'rotor-section.jpg')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--moon-radius',type=float,default=.357)
    parser.add_argument('--sun-radius',type=float,default=DEFAULT_DESIGN.sun)
    parser.add_argument('--orbit-radius',type=float,default=DEFAULT_DESIGN.orbit)
    parser.add_argument('--angles',type=float,nargs='+',default=(0,69,90,111))
    args = parser.parse_args()
    proof(args.moon_radius,Design(args.orbit_radius,args.sun_radius),args.angles,args.out)
