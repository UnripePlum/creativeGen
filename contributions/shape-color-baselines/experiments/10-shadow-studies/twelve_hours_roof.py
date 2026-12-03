"""Render the clock's dawn roof reveal with its two concealed optical paths."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import map_coordinates


FPS = 24
FRAMES = 108
SIZE = (1280, 720)
RASTER = (960, 540)
SKY_SIZE = (480, 270)
OUTPUT = (Path(__file__).resolve().parents[2] / "runs/e10-shadow-studies/clock-dial"
          / "twelve-hours/sky-study/closed-room/roof")


def normalized(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def smooth(start, end, value):
    weight = np.clip((value - start) / (end - start), 0., 1.)
    return weight * weight * (3. - 2. * weight)


SUN = normalized((-.006, 1., .081))
UP = np.array((0., 0., 1.))
APERTURE = np.array((.06, 1.03, 1.12))
MIRROR = np.array((.06, 1.03, 3.09))
ROOF = 1.09
MIRROR_NORMAL = normalized(SUN - UP)
MIRROR_TANGENT = normalized(np.cross(MIRROR_NORMAL, UP))
MIRROR_ACROSS = normalized(np.cross(MIRROR_TANGENT, MIRROR_NORMAL))


@dataclass
class Face:
    vertices: np.ndarray
    normal: np.ndarray
    color: np.ndarray
    material: int


class Model:
    def __init__(self):
        self.faces = []
        self.random = np.random.default_rng(416)

    def face(self, vertices, color, material=0, normal=None):
        vertices = np.asarray(vertices, dtype=float)
        if normal is None:
            normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
        tone = self.random.uniform(.96, 1.04) if material else 1.
        self.faces.append(Face(vertices, normalized(normal), np.array(color) * tone, material))

    def box(self, low, high, color, material=0):
        x0, y0, z0 = low
        x1, y1, z1 = high
        xyz = ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
               (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))
        for corners in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
                        (2, 3, 7, 6), (3, 0, 4, 7)):
            self.face([xyz[index] for index in corners], color, material)

    def ring(self, center, axis, profile, colors, sides=24):
        axis = normalized(axis)
        tangent = normalized(np.cross(axis, (0, 1, 0) if abs(axis[1]) < .95 else (1, 0, 0)))
        bitangent = np.cross(axis, tangent)
        angle = np.arange(sides) * (2 * np.pi / sides)
        radial = np.cos(angle[:, None]) * tangent + np.sin(angle[:, None]) * bitangent
        circles = [center + offset * axis + radius * radial for radius, offset in profile]
        for band, (lower, upper) in enumerate(zip(circles, circles[1:])):
            for index in range(sides):
                next_index = (index + 1) % sides
                vertices = (lower[index], lower[next_index], upper[next_index], upper[index])
                if profile[band][0] == 0:
                    vertices = vertices[1:]
                if profile[band + 1][0] == 0:
                    vertices = vertices[:3]
                self.face(vertices, colors[band])

    def pipe(self, points, radius, color, sides=12):
        points = np.asarray(points)
        direction = normalized(points[-1] - points[0])
        end = (0, 1, 0) if abs(direction[1]) < .95 else (1, 0, 0)
        rings = []
        angles = 2 * np.pi * np.arange(sides) / sides
        for index, point in enumerate(points):
            axis = normalized(points[min(index + 1, len(points) - 1)] - points[max(index - 1, 0)])
            tangent = normalized(np.cross(axis, end))
            lateral = np.cross(axis, tangent)
            rings.append(point + radius * (np.cos(angles[:, None]) * tangent
                                            + np.sin(angles[:, None]) * lateral))
        for lower, upper in zip(rings, rings[1:]):
            for index in range(sides):
                next_index = (index + 1) % sides
                self.face((lower[index], lower[next_index], upper[next_index], upper[index]), color)


def build_roof():
    model = Model()
    concrete = (67, 72, 75)
    seams = (35, 42, 46)
    zinc = (47, 56, 59)
    # The opening in the near wall is the architectural section through the roof.
    model.box((-10, -.13, -3.75), (-3.27, 8.2, ROOF - .06), concrete, 2)
    model.box((3.29, -.13, -3.75), (10., 8.2, ROOF - .06), concrete, 2)
    model.box((-3.27, 5.2, -3.75), (3.29, 8.2, ROOF - .06), (32, 39, 42), 2)
    model.box((-3.27, -.13, -3.78), (3.29, 5.2, -3.57), (36, 40, 41), 2)
    model.box((-10, 6.9, -3.7), (10., 11.5, ROOF), (58, 65, 69), 2)

    plate_edges = (-10., -7.0, -4.6, -2.15, -.49, .61, 2.25, 4.7, 7.05, 10.)
    rows = ((-.19, .49), (.49, 1.58), (1.58, 3.42), (3.42, 5.26), (5.26, 7.),
            (7., 9.19), (9.19, 11.5))
    for index, (y0, y1) in enumerate(rows):
        for x0, x1 in zip(plate_edges, plate_edges[1:]):
            if index == 1 and x0 == -.49:
                continue
            model.box((x0 + .012, y0 + .013, .80), (x1 - .012, y1 - .013, ROOF),
                      (65, 74, 80), 1)

    # Framed lintel and chamfered edges around the revealed section.
    model.box((-10, -.26, .83), (10., -.16, 1.085), (90, 92, 89), 2)
    for x0, x1 in ((-10., -3.26), (3.27, 10.)):
        model.box((x0, -.28, .20), (x1, -.135, .30), seams, 2)
        model.box((x0, -.28, -.97), (x1, -.135, -.89), seams, 2)
    for x in (-3.27, 3.29):
        model.box((x - .14, -.21, -3.55), (x + .14, .19, .84), (65, 69, 68), 2)

    # Set-back masses and narrow coping pick out the building against the hills.
    model.box((-10., 10.92, 1.08), (10., 11.48, 1.65), (73, 80, 83), 2)
    model.box((-10., 10.87, 1.65), (10., 11.5, 1.73), (98, 105, 107), 2)
    model.box((-9.97, 3.51, 1.08), (-9.38, 11.5, 1.58), (67, 75, 83), 2)
    model.box((9.39, 2.45, 1.08), (9.96, 11.5, 1.59), (67, 75, 83), 2)
    model.box((-7.92, 5.46, 1.08), (-5.12, 8.1, 2.51), (63, 72, 80), 2)
    model.box((-8.03, 5.34, 2.51), (-5.03, 8.2, 2.66), (83, 91, 95), 2)
    model.box((-7.22, 5.435, 1.12), (-6.08, 5.46, 2.19), (34, 43, 50))
    for z in np.linspace(1.27, 2.13, 9):
        model.box((-7.15, 5.416, z), (-6.15, 5.438, z + .022), (78, 88, 92))
    for x in (-8.66, 6.93, 7.48):
        model.box((x - .085, 8.54, 1.08), (x + .085, 8.72, 1.59), zinc)

    # Dark metal lift and aperture, with the plane of the collector set to reflect down.
    aperture = [(0.48, -.16), (.55, -.11), (.55, .07), (.48, .14), (.39, .14),
                (.31, .055), (.31, -.42)]
    aperture_shades = ((52, 51, 46), (61, 62, 59), (144, 139, 123), (111, 107, 92),
                       (104, 78, 48), (28, 28, 31))
    model.ring(APERTURE, UP, aperture, aperture_shades, 28)
    for x in (-.90, .98):
        model.box((x - .16, .92, 1.09), (x + .16, 1.51, 1.19), zinc)
        model.pipe(((x, 1.21, 1.13), (x, 1.21, 2.82), (x * .87, 1.16, 3.03)), .102, (70, 77, 76))
        model.pipe(((x, 1.18, 2.82), (x, 1.49, 2.00), (x, 1.67, 1.16)), .079, (49, 60, 64))
        trunnion = np.array((x * .9, 1.09, 2.96))
        model.ring(trunnion, (1, 0, 0), ((.0, -.12), (.178, -.12), (.21, -.08),
                   (.21, .08), (.172, .12), (.0, .12)),
                   ((112, 111, 97), (137, 123, 101), (83, 86, 82), (137, 127, 105), (95, 93, 83)), 16)

    rim = ((1.098, -.054), (1.176, -.048), (1.214, -.018), (1.218, .026), (1.173, .060), (.0, .057))
    mirror_shades = ((147, 150, 142), (111, 122, 121), (179, 166, 132), (220, 190, 136), (144, 169, 171))
    model.ring(MIRROR, MIRROR_NORMAL, rim, mirror_shades, 44)
    angles = np.arange(44) * (2 * np.pi / 44)
    mirror_radial = np.cos(angles[:, None]) * MIRROR_TANGENT + np.sin(angles[:, None]) * MIRROR_ACROSS
    model.face(MIRROR - .052 * MIRROR_NORMAL + 1.105 * mirror_radial, (109, 133, 145), 3, -MIRROR_NORMAL)

    # Both internal paths start at the same splitter and turn at right angles in plan.
    splitter = np.array((.06, 1.03, -.89))
    west = np.array(((-.02, 1.03, -.92), (-.33, 1.03, -1.10), (-.84, 1.03, -1.21),
                     (-2.03, 1.03, -1.35), (-2.59, 1.03, -1.63), (-2.73, 1.03, -2.52)))
    north = np.array(((.06, 1.03, -.94), (.15, 1.33, -1.09), (.21, 1.74, -1.18),
                      (.21, 2.91, -1.39), (.21, 3.43, -1.63), (.21, 3.57, -2.52)))
    shaft = np.array((splitter, splitter + (0., 0., .19), APERTURE - (0., 0., .24)))
    model.pipe(shaft, .185, (79, 72, 62), 14)
    for path in (west, north):
        model.pipe(path, .145, (87, 71, 54), 10)
        for point, direction in ((path[2], path[3] - path[2]), (path[3], path[3] - path[2]),
                                 (path[-1] + (0., 0., .055), (0, 0, 1))):
            model.ring(point, direction, ((.145, -.036), (.178, -.019), (.178, .019), (.145, .036)),
                       ((105, 94, 74), (108, 97, 77), (105, 94, 74)), 10)
    model.ring(splitter, UP, ((.0, -.225), (.25, -.225), (.33, -.14), (.33, .17),
               (.217, .227), (.217, .28)), ((72, 62, 50), (127, 100, 68), (63, 56, 48),
                                           (121, 97, 65), (97, 87, 69)), 16)
    glow_paths = (west.copy(), north.copy(), shaft.copy())
    for path in glow_paths:
        path[:, 1] -= .155
        path[:, 0] += .050
    return model.faces, glow_paths


class Camera:
    def __init__(self, time):
        travel = smooth(-.06, .84, time)
        lift = smooth(.10, .77, time)
        self.eye = np.array((2.32 + 4.37 * travel, -4.51 - 8.12 * travel, -2.82 + 8.00 * lift))
        target = np.array((.32 + .57 * travel, .97 + .46 * travel, -1.09 + 3.38 * lift))
        self.forward = normalized(target - self.eye)
        self.right = normalized(np.cross(self.forward, UP))
        self.up = np.cross(self.right, self.forward)
        self.transform = np.stack((self.right, -self.up, self.forward))
        self.focal = 736. - 13. * smooth(.56, .89, time)
        self.center = np.array((RASTER[0] / 2, RASTER[1] / 2))

    def project(self, positions):
        points = (positions - self.eye) @ self.transform.T
        return points[:, :2] / points[:, 2, None] * self.focal + self.center, points[:, 2]

    def pixel_rays(self):
        x, y = np.meshgrid(np.linspace(0, RASTER[0], SKY_SIZE[0], dtype=np.float32),
                           np.linspace(0, RASTER[1], SKY_SIZE[1], dtype=np.float32))
        rays = (self.forward + ((x - self.center[0]) / self.focal)[..., None] * self.right
                - ((y - self.center[1]) / self.focal)[..., None] * self.up)
        return rays / np.linalg.norm(rays, axis=2, keepdims=True)


class Film:
    def __init__(self):
        faces, self.glow_paths = build_roof()
        self.groups = []
        for size in sorted({len(face.vertices) for face in faces}):
            group = [face for face in faces if len(face.vertices) == size]
            self.groups.append((np.stack([face.vertices for face in group]),
                                np.stack([face.normal for face in group]),
                                np.stack([face.color for face in group]),
                                np.array([face.material for face in group])))
        self.noise = np.random.default_rng(733)
        self.cloud = self.noise.random((144, 144), dtype=np.float32)
        self.stone = self.noise.standard_normal((512, 512), dtype=np.float32)
        grid_x, grid_y = np.meshgrid(np.linspace(-1, 1, RASTER[0]), np.linspace(-1, 1, RASTER[1]))
        self.vignette = (1. - .18 * (grid_x**2 + grid_y**2)**1.20).astype(np.float32)
        self.stipple = self.noise.standard_normal(RASTER[::-1], dtype=np.float32)

    def sample(self, texture, x, y):
        return map_coordinates(texture, (y, x), order=1, mode="grid-wrap", prefilter=False)

    def sky(self, camera, time):
        rays = camera.pixel_rays().astype(np.float32)
        zenith = rays[:, :, 2]
        azimuth = np.arctan2(rays[:, :, 0], rays[:, :, 1])
        sun_dist = np.linalg.norm(rays - SUN.astype(np.float32), axis=2)
        band = np.exp(-np.maximum(0., zenith) * 7.8)
        glow = np.exp(-sun_dist * 5.4)
        aureole = np.exp(-(sun_dist / .052) ** 1.30)
        white = 1. - smooth(.0105, .012, sun_dist)
        sky = (np.array((44., 64., 84.), dtype=np.float32) + band[..., None] * (97., 51., 22.)
               + glow[..., None] * (86., 66., 39.) + aureole[..., None] * (75., 51., 33.)
               + white[..., None] * (97., 126., 140.))

        # Wind moves high, optically thin cloud in angular space behind the roof.
        px = azimuth * 19 + 20 + time * .28
        py = (zenith + .021 * np.sin(azimuth * 5.8)) * 119 + 55
        detail = (.62 * self.sample(self.cloud, px, py) + .26 * self.sample(self.cloud, px * 2.5, py * 2.8)
                  + .08 * self.sample(self.cloud, px * 5.2, py * 6.2) + .04 * self.sample(self.cloud, px * 12, py * 12))
        cloud = smooth(.44, .83, detail) * smooth(.004, .053, zenith) * (1 - smooth(.19, .31, zenith))
        sky += cloud[..., None] * (-.39 * sky + (38., 37., 43.))
        sky += cloud[..., None] * glow[..., None] * (45., 24., 12.)
        sky += (cloud * (1. - smooth(.03, .13, zenith)))[..., None] * (25., 14., 9.)

        # Each ridge uses a fixed, irregular profile so the landscape pans with the lens.
        for number, (level, ampl, tint) in enumerate(((.005, .037, (109, 104, 112)),
                                                     (-.043, .057, (74, 81, 97)),
                                                     (-.093, .089, (47, 61, 77)),
                                                     (-.15, .105, (29, 45, 59)),
                                                     (-.20, .124, (19, 32, 40)))):
            origin = 22.8 * number + 7.4
            broad = .38 * np.sin(azimuth * (8 + 2 * number) + number * 1.6)
            broad += .24 * np.sin(azimuth * (23 + 3 * number) + number * 3.2)
            variation = self.sample(self.cloud, azimuth * (25 + 3 * number) + origin,
                                    np.full_like(azimuth, 60.1 + number * 9.1))
            rough = self.sample(self.cloud, azimuth * 145 + origin, np.full_like(azimuth, 14.3 + number * 4.6))
            ridge = level + ampl * (.45 + broad + .38 * (variation - .5)) + .005 * (rough - .5)
            silhouette = 1. - smooth(ridge - .002, ridge + .002, zenith)
            falloff = smooth(-.22, .012, zenith - ridge)
            terrain = np.array(tint) + falloff[..., None] * (8, 4, 2) + glow[..., None] * (24, 16, 7)
            sky += silhouette[..., None] * (terrain - sky)

        daylight = smooth(.24, .60, time)
        sky = sky * daylight + (1. - daylight) * np.array((18., 20., 20.))
        return Image.fromarray(np.uint8(np.clip(sky, 0, 255))).resize(RASTER, Image.Resampling.BICUBIC), rays


def visible_faces(groups, camera):
    polygons = []
    for vertices, normals, colors, materials in groups:
        center = vertices.mean(axis=1)
        front = ((camera.eye - center) * normals).sum(axis=1) >= 0
        indices = np.flatnonzero(front)
        points = (vertices[indices] - camera.eye) @ camera.transform.T
        diffuse = np.maximum(0, normals[indices] @ SUN)
        skyward = np.clip(normals[indices, 2], 0, 1)
        interior = np.clip((center[indices, 2] + 1.2) / 2.1, 0., 1.)
        shade = colors[indices] * (.31 + .53 * skyward[:, None] + .39 * interior[:, None])
        shade += (.78 + .22 * interior[:, None]) * diffuse[:, None] * (41, 29, 16)
        shade += skyward[:, None] * (0, 4, 8)
        for face, color, material in zip(points, shade, materials[indices]):
            near = .12
            if (face[:, 2] <= near).all():
                continue
            if (face[:, 2] <= near).any():
                face = clip_near(face, near)
            depth = face[:, 2].mean()
            position = face[:, :2] / face[:, 2, None] * camera.focal + camera.center
            if (position[:, 0] < 0).all() or (position[:, 0] >= RASTER[0]).all():
                continue
            if (position[:, 1] < 0).all() or (position[:, 1] >= RASTER[1]).all():
                continue
            polygons.append((depth, list(map(tuple, position)), tuple(np.int32(np.clip(color, 0, 255))), int(material)))
    return sorted(polygons, key=lambda face: face[0], reverse=True)


def clip_near(face, distance):
    clipped = []
    for current, following in zip(face, np.roll(face, -1, axis=0)):
        current_in = current[2] > distance
        next_in = following[2] > distance
        if current_in:
            clipped.append(current)
        if current_in != next_in:
            weight = (distance - current[2]) / (following[2] - current[2])
            clipped.append(current + weight * (following - current))
    return np.array(clipped)


def draw_beam(camera, start, end, radius, strength):
    mask = Image.new("L", RASTER)
    if strength <= 0:
        return mask
    start, end = np.asarray(start), np.asarray(end)
    side = normalized(np.cross(end - start, camera.eye - start))
    points, depths = camera.project(np.stack((start - side * radius[0], start + side * radius[0],
                                              end + side * radius[1], end - side * radius[1])))
    if depths.min() > .12:
        ImageDraw.Draw(mask).polygon(list(map(tuple, points)), fill=int(255 * strength))
    return mask


def tone_materials(frame, materials, film, camera, rays):
    texture = np.asarray(materials)
    stone = (texture == 1) | (texture == 2)
    if stone.any():
        plane_distance = (ROOF - camera.eye[2]) / np.minimum(rays[:, :, 2], -.011)
        top_x = camera.eye[0] + plane_distance * rays[:, :, 0]
        top_y = camera.eye[1] + plane_distance * rays[:, :, 1]
        front_distance = (-.16 - camera.eye[1]) / np.maximum(rays[:, :, 1], .08)
        front_x = camera.eye[0] + front_distance * rays[:, :, 0]
        front_y = camera.eye[2] + front_distance * rays[:, :, 2]
        for material, x, y in ((1, top_x, top_y), (2, front_x, front_y)):
            y *= 1.038
            coarse = film.sample(film.stone, x * 5, y * 5)
            medium = film.sample(film.stone, x * 27, y * 27)
            variation = (coarse * 3.4 + medium * 3.3).astype(np.float32)
            variation = np.asarray(Image.fromarray(variation).resize(RASTER, Image.Resampling.BILINEAR))
            frame += (texture == material)[..., None] * variation[..., None]
        frame += stone[..., None] * film.stipple[..., None] * 2.25
    mirror = texture == 3
    if mirror.any():
        glass = MIRROR - .052 * MIRROR_NORMAL
        depth = ((glass - camera.eye) @ MIRROR_NORMAL) / np.maximum(rays @ MIRROR_NORMAL, .015)
        surface = camera.eye - glass + depth[..., None] * rays
        horizontal, vertical = surface @ MIRROR_TANGENT, surface @ MIRROR_ACROSS
        dark = smooth(-.91, .54, vertical + horizontal * .31)
        edge = np.exp(-((vertical + .20 * horizontal + .17) / .30) ** 2)
        glint = np.exp(-((vertical + .49 * horizontal + .37) / .105) ** 2)
        facets = np.zeros_like(vertical)
        for seam in (-.66, -.34, 0., .34, .66):
            facets += np.exp(-((vertical - seam) / .009) ** 2) * .37
        reflection = (np.array((54., 63., 68.)) + dark[..., None] * (31., 36., 40.)
                      + edge[..., None] * (64., 39., 25.) + glint[..., None] * (36., 27., 17.)
                      + facets[..., None] * (30., 29., 25.))
        reflection = Image.fromarray(np.uint8(np.clip(reflection, 0, 255))).resize(RASTER, Image.Resampling.BICUBIC)
        frame[mirror] = np.asarray(reflection)[mirror]
    return frame


def render(film, time):
    camera = Camera(time)
    backdrop, rays = film.sky(camera, time)
    mask = Image.new("L", RASTER)
    draw, material_draw = ImageDraw.Draw(backdrop), ImageDraw.Draw(mask)
    for _, polygon, color, material in visible_faces(film.groups, camera):
        draw.polygon(polygon, fill=color)
        material_draw.polygon(polygon, fill=material)
    frame = tone_materials(np.array(backdrop, dtype=np.float32), mask, film, camera, rays)

    up = smooth(.41, .70, time)
    inside = 1. - .42 * smooth(.43, .72, time)
    core = Image.new("L", RASTER)
    core_draw = ImageDraw.Draw(core)
    if inside > .0:
        for route in film.glow_paths:
            points, depth = camera.project(route)
            if depth.min() > .12:
                core_draw.line(list(map(tuple, points)), fill=int(228 * inside),
                               width=max(2, int(26. / depth.mean())), joint="curve")
    if up > .0:
        down = draw_beam(camera, MIRROR - (0, 0, .15), APERTURE + (0, 0, .13), (.25, .18), .46 * up)
        frame += np.asarray(down.filter(ImageFilter.GaussianBlur(4)), dtype=np.float32)[..., None] * (1., .64, .27)
        core_ray = draw_beam(camera, MIRROR - (0, 0, .22), APERTURE + (0, 0, .11), (.07, .04), .29 * up)
        frame += np.asarray(core_ray.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)[..., None] * (1., .83, .57)
        for length, strength in ((7.0, .075), (22., .042), (74., .021)):
            strike = draw_beam(camera, MIRROR + SUN * .29, MIRROR + SUN * length, (.25, .54), strength * up)
            frame += np.asarray(strike.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)[..., None] * (1., .74, .32)
        projected, depths = camera.project(np.stack((APERTURE + (0, 0, .14), MIRROR + np.array((.87, 0., .42)))))
        sparkle = Image.new("L", RASTER)
        sparkle_draw = ImageDraw.Draw(sparkle)
        for (x, y), z, strength in zip(projected, depths, (.64, .59)):
            if z > .12:
                radius = 52 / z
                sparkle_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=int(255 * strength * up))
        frame += np.asarray(sparkle.filter(ImageFilter.GaussianBlur(8)), dtype=np.float32)[..., None] * (1., .64, .25)
        frame += np.asarray(sparkle.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)[..., None] * (.8, .62, .28)

    for spread, intensity, hue in ((21, 1.75, (1., .58, .21)), (6, 1.3, (1., .64, .25)),
                                   (1.5, .81, (1., .74, .37))):
        frame += np.asarray(core.filter(ImageFilter.GaussianBlur(spread)), dtype=np.float32)[..., None] * intensity * hue
    frame += np.asarray(core, dtype=np.float32)[..., None] * (.45, .44, .31)
    exposure = .90 + .11 * smooth(.25, .83, time)
    grain = film.noise.standard_normal(RASTER[::-1], dtype=np.float32)
    frame = frame * (film.vignette[..., None] * exposure) + grain[..., None] * 1.18
    return Image.fromarray(np.uint8(np.clip(frame, 0, 255))).resize(SIZE, Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--preview", action="store_true", help="Render a contact sheet for the camera move.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    film = Film()
    if args.preview:
        sheet = Image.new("RGB", (1280, 1080))
        for index, time in enumerate((0., .26, .43, .57, .71, 1.)):
            frame = render(film, time).resize((640, 360), Image.Resampling.LANCZOS)
            sheet.paste(frame, (640 * (index % 2), 360 * (index // 2)))
        sheet.save(args.output / "roof-preview.jpg", quality=94)
        return

    destination = args.output / "roof.mp4"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1280x720", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in range(FRAMES):
            frame = render(film, index / (FRAMES - 1))
            encoder.stdin.write(frame.tobytes())
            if index % FPS == 0:
                print(f"Rendered {index + 1}/{FRAMES}", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg could not encode the roof reveal")
    frame.save(args.output / "roof-final.jpg", quality=96, subsampling=0)


if __name__ == "__main__":
    main()
