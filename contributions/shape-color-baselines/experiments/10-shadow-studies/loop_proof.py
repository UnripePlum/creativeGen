"""Show the optically ideal cubic carrier and the fixed wall in one camera."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from loop_orbit import Stage
from render import e04, surface, transform
from reef_carrier import cells


class Camera:
    width, height = 1100, 710
    scale = 2.45
    horizontal_center = 48
    vertical_center = 60

    def __init__(self):
        yaw, pitch = np.deg2rad((53., 12.))
        self.right = np.array((np.cos(yaw), -np.sin(yaw), 0.))
        self.forward = np.array((-np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch),
                                 -np.sin(pitch)))
        self.up = np.cross(self.forward, self.right)
        self.basis = np.stack((self.right, self.up, self.forward), axis=1)

    def view(self, points):
        view = points @ self.basis
        view[..., 0] = self.width/2 + self.scale*(view[..., 0]-self.horizontal_center)
        view[..., 1] = self.height/2 - self.scale*(view[..., 1]-self.vertical_center)
        return view

    def wall_view(self, stage, image):
        def world(x, y):
            return ((x-stage.width/2)/stage.ppu, stage.wall,
                    stage.z0-(y-stage.height/2)/stage.ppu)
        origin, horizontal, vertical = self.view(np.array((world(0, 0), world(1, 0), world(0, 1))))[:, :2]
        basis = np.column_stack((horizontal-origin, vertical-origin, origin))
        inverse = np.linalg.inv(np.vstack((basis, (0, 0, 1))))
        return image.transform((self.width, self.height), Image.Transform.AFFINE,
                               tuple(inverse[:2].ravel()), Image.Resampling.BICUBIC,
                               fillcolor=(16, 13, 15))

    def raster(self, faces):
        quads = np.arange(faces.shape[0]*4, dtype=np.int32).reshape(-1, 4)
        triangles = quads[:, ((0, 1, 2), (0, 2, 3))].reshape(-1, 3)
        return e04.rasterize(self.view(faces.reshape(-1, 3)), triangles, self.width, self.height)


def render_carrier(image, camera, faces, tags, moving, hard_depth):
    depth, triangle = camera.raster(faces)
    visible = np.isfinite(depth) & (depth < hard_depth)
    surface_ids = np.where(visible, triangle//2, -1)
    seams = np.zeros_like(visible)
    seams[1:] |= surface_ids[1:] != surface_ids[:-1]
    seams[:, 1:] |= surface_ids[:, 1:] != surface_ids[:, :-1]
    is_moving = moving[surface_ids[visible]]
    tint = np.where(is_moving[:, None], (109, 188, 179), (90, 133, 150))
    weight = np.where(seams[visible], .62, np.where(is_moving, .17, .10))[:, None]
    values = np.asarray(image).copy()
    values[visible] = np.rint(values[visible]*(1-weight)+tint*weight).astype(np.uint8)
    edges = np.concatenate((faces, faces[:, :1]), axis=1)
    projected = camera.view(edges)
    far_first = np.argsort(-projected[..., 2].mean(axis=1))
    base = Image.fromarray(values).convert('RGBA')
    overlay = Image.new('RGBA', base.size)
    draw = ImageDraw.Draw(overlay)
    for index in far_first:
        upper = tags[index, 2]>0
        ink = (108, 185, 177, 125) if upper else (88, 138, 150, 69)
        draw.line(tuple(map(tuple, projected[index, :, :2])), fill=ink, width=1)
    return Image.alpha_composite(base, overlay).convert('RGB')


def proof(source, angle, out):
    report = json.loads((source/'study.json').read_bytes())
    with np.load(source/'cube.npz') as data:
        points = data['stock']
        count = int(data['moving_voxels'])
    stage = Stage(report['source_distance'], report['source_z'], report['wall_center_z'],
                  report['wall_height'], report['wall_y'])
    radians = np.deg2rad(angle)
    wall = stage.wall_view(stage.cast(points[count:]), stage.cast(points[:count], radians))
    camera = Camera()
    shot = np.asarray(camera.wall_view(stage, wall)).copy()
    n = report['grid']
    body, normals, _, tags = surface(points, n, 0.)
    active = tags[:, 2]>0
    body, normals = transform(body, normals, active, 2, radians)
    depth, triangle = camera.raster(body)
    visible = np.isfinite(depth)
    tint = np.where(active[:, None], (136, 199, 178), (220, 157, 78))
    illumination = .34+.62*np.maximum(0, normals @ (.56, .66, .50))
    flat = np.clip(tint*illumination[:, None]+[5, 6, 9], 0, 255)
    shot[visible] = flat[triangle[visible]//2].astype(np.uint8)
    clear, slots = cells(n, 1.9)
    top = slots[:, 2]>0
    clear, _ = transform(clear, np.zeros((len(clear), 3)), top, 2, radians)
    image = render_carrier(Image.fromarray(shot), camera, clear, slots, top, depth)
    image.save(out, quality=96)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--angle', type=float, default=207.)
    args = parser.parse_args()
    proof(args.source, args.angle, args.out)
