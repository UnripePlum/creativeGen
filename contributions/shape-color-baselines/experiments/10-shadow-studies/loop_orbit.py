"""Project a moth circling its lantern using four positive upper-layer turns."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

from loop_replay import move, rotate
from two_walls import extract_mask


GRID = 117
FPS = 24
SIZE = (720, 540)
TURN = (2, 1, 1)


def raw_mask(path, crop=None, fill_holes=False):
    with Image.open(path) as image:
        mask, _ = extract_mask(image.crop(crop) if crop is not None else image)
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    picture = Image.fromarray(mask)
    return picture.crop(picture.getbbox()).convert('L')


def archive_board(paths, output):
    paths = sorted(paths, key=lambda path:path.stem)
    board = Image.new('RGB', (170*5, 185*((len(paths)+4)//5)), '#231c18')
    draw = ImageDraw.Draw(board)
    for i, path in enumerate(paths):
        x, y = i%5*170, i//5*185
        caption = path.stem
        try:
            mask = raw_mask(path)
        except ValueError:
            with Image.open(path) as image:
                mask = ImageOps.invert(image.convert('L')).point(lambda value: 255*(value>127))
            caption += ' / rejected'
        mask = ImageOps.contain(mask, (132, 132))
        board.paste('#ffe2ac', (x+(170-mask.width)//2, y+18), mask)
        draw.text((x+12, y+158), caption, '#ffe2ac')
    output.parent.mkdir(parents=True, exist_ok=True)
    board.save(output)


def fitted(path, box, crop=None, fill_holes=False):
    small = ImageOps.contain(raw_mask(path, crop, fill_holes), box, Image.Resampling.LANCZOS)
    z, x = np.nonzero(np.asarray(small) > 112)
    return x-small.width//2, small.height//2-z


def inserts(moth, lantern, radius, lantern_crop, dual_profile=False, widths=None,
            fill_profile=False):
    x, z = fitted(moth, ((widths or (51, 36))[0], 34), fill_holes=fill_profile)
    if dual_profile:
        # Orthogonal channels share their vertical rows. At each row retain
        # exactly the volume permitted by both moth outlines.
        depth, depth_z = np.rint(.7*x).astype(int), z
        if widths is not None:
            mask = raw_mask(moth, fill_holes=fill_profile)
            front = ImageOps.contain(mask, (widths[0], 34), Image.Resampling.LANCZOS)
            side_size = (round(front.width*widths[1]/widths[0]), front.height)
            side = mask.resize(side_size, Image.Resampling.LANCZOS)
            depth_z, depth = np.nonzero(np.asarray(side)>112)
            depth_z = side.height//2-depth_z
            depth = depth-side.width//2
        flyers = []
        for height in np.unique(z):
            row = z==height
            horizontal, along_beam = np.meshgrid(x[row], np.unique(depth[depth_z==height]))
            flyers.extend(zip(horizontal.ravel(), radius+along_beam.ravel(),
                              np.full(horizontal.size, height+38)))
        flyers = np.asarray(flyers)
    else:
        # A bent plate becomes edge-on when the moth crosses each wall extreme.
        camber = np.rint(4*((x/26)**2-.18)).astype(int)
        flyers = np.column_stack((np.repeat(x, 3), radius+np.repeat(camber, 3)+
                                  np.tile((-1, 0, 1), len(x)), np.repeat(z+38, 3)))
    x, z = fitted(lantern, (49, 51), lantern_crop)
    fixture = np.column_stack((np.repeat(x, 3), np.tile((-1, 0, 1), len(x)),
                              np.repeat(z-15, 3)))
    assert min(flyers[:, 2]) >= GRID//6+.5 and max(fixture[:, 2]) < GRID//6+.5
    assert np.max(np.abs(flyers)) <= GRID//2
    return flyers.astype(np.int16), fixture.astype(np.int16)


class Stage:
    """Render projected voxel faces from one fixed point source onto a fixed wall."""

    def __init__(self, distance, source_z, center_z, span, wall=-103, size=SIZE):
        self.width, self.height = size
        self.z0 = center_z
        self.ppu = size[1]/span
        self.distance = distance
        self.source_z = source_z
        self.wall = wall
        y, x = np.indices((self.height, self.width), dtype=np.float32)
        x = (x-self.width/2)/(self.ppu*span*.51)
        y = (y-self.height/2)/(self.ppu*span*.485)
        circle = np.hypot(x, y)
        glow = (1/(1+np.exp(np.clip((circle-.98)*15, -60, 60))) * np.exp(-.44*circle**2))
        generator = np.random.default_rng(11029)
        grain = generator.normal(0, .62, glow.shape)
        tone = np.array([16., 13., 15.]) + glow[:, :, None]*[220, 150, 74]
        self.wall_rgb = tone+grain[:, :, None]
        self.ambient = np.array([17., 14., 16.])+grain[:, :, None]*.32
        self.corners = np.array(((-.5,-.5,-.5),(-.5,-.5,.5),(-.5,.5,-.5),(-.5,.5,.5),
                                 (.5,-.5,-.5),(.5,-.5,.5),(.5,.5,-.5),(.5,.5,.5)))

    def project(self, point):
        scale = (self.distance-self.wall)/(self.distance-point[..., 1])
        x = self.width*.5 + self.ppu*scale*point[..., 0]
        wall_z = self.source_z + scale*(point[..., 2]-self.source_z)
        y = self.height*.5 - self.ppu*(wall_z-self.z0)
        return np.stack((x, y), axis=-1)

    def cast(self, voxels, angle=0.):
        cubes = voxels[:, None, :] + self.corners[None]
        corners = self.project(rotate(cubes.reshape(-1,3), 2, angle).reshape(cubes.shape))
        nearest = np.floor(corners.min(axis=1)).astype(int)
        farthest = np.ceil(corners.max(axis=1)).astype(int)
        plate = Image.new('L', (self.width, self.height))
        draw = ImageDraw.Draw(plate)
        for (x, y), (xx, yy) in zip(nearest, farthest):
            draw.rectangle((x, y, xx, yy), fill=255)
        return np.asarray(plate)

    def wall_view(self, fixture, flyer):
        void = ndimage.gaussian_filter(np.maximum(fixture, flyer).astype(np.float32)/255, 1.12)
        transmittance = 1-.94*void[:, :, None]
        pixels = self.ambient+(self.wall_rgb-self.ambient)*transmittance
        return Image.fromarray(np.rint(pixels).clip(0,255).astype(np.uint8))


def fit_optical_moth(stage, moth, radius, widths, diagonal_padding):
    """Keep the moth outline recognizable under the rotating actual point rays."""
    x, y, z = np.meshgrid(np.arange(-29,30), np.arange(radius-25,radius+26),
                          np.arange(20,56), indexing='ij')
    world = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(np.int16)
    mask = raw_mask(moth, fill_holes=True)
    primary = ImageOps.contain(mask, (widths[0], 31), Image.Resampling.LANCZOS)
    width, height = primary.size
    allowed = np.ones(len(world), dtype=bool)
    targets = []
    for i in range(8):
        theta = i*np.pi/4
        center = rotate(np.array([[0., radius, 37.]]), 2, theta)[0]
        center_px = stage.project(center)
        stretch = np.hypot(np.cos(theta), (widths[1]/widths[0])*np.sin(theta))
        scale = stage.ppu*(stage.distance-stage.wall)/(stage.distance-center[1])
        dim = round(width*scale*stretch), round(height*scale)
        limits = (round(center_px[0]-dim[0]/2), round(center_px[1]-dim[1]/2))
        painted = Image.new('L', (stage.width, stage.height))
        painted.paste(mask.resize(dim, Image.Resampling.LANCZOS), limits)
        binary = np.asarray(painted)>112
        targets.append(binary)
        padding = diagonal_padding if i%2 else 2
        padded = ndimage.maximum_filter(binary, size=2*padding+1)
        pixels = np.rint(stage.project(rotate(world, 2, theta))).astype(int)
        px, py = pixels[:, 0], pixels[:, 1]
        valid = (0<=px) & (px<stage.width) & (0<=py) & (py<stage.height)
        allowed &= valid & padded[py.clip(0, stage.height-1), px.clip(0, stage.width-1)]
    fitted = world[allowed]
    if not len(fitted):
        raise ValueError('Optical fit retained zero moth voxels')
    scores = []
    for index, target in enumerate(targets):
        shadow = stage.cast(fitted, index*np.pi/4)>0
        scores.append(float((shadow & target).sum()/(shadow | target).sum()))
    return fitted, scores


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    moth, lantern = args.moth_file or args.source/args.moth, args.source/args.lantern
    flyers, fixture = inserts(moth, lantern, args.radius, args.lantern_crop,
                              args.dual_profile, args.profile_widths, args.fill_profile)
    stage = Stage(args.distance, args.source_z, args.center_z, args.span, args.wall)
    optical_iou = None
    if args.optical_fit:
        flyers, optical_iou = fit_optical_moth(stage, moth, args.radius,
                                              args.profile_widths or (53, 44),
                                              args.diagonal_padding)
    stock = np.vstack((flyers, fixture))
    path = [stock.copy()]
    for _ in range(4):
        path.append(move(path[-1], GRID, TURN))
    assert np.array_equal(path[0], path[-1])
    assert all(not np.array_equal(path[0], step) for step in path[1:-1])
    assert all(np.array_equal(step[len(flyers):], fixture) for step in path)
    shadow = stage.cast(fixture)
    panels = []
    motion = []
    frames = args.frames
    segment = frames//4
    wait = args.detent_frames
    if not 0 <= wait < segment-1:
        raise ValueError('Detent must leave room for the next quarter-turn')
    sampled_frames = {quarter*segment+index for quarter in range(4)
                      for index in (0, (segment+wait)//2)}
    media = args.out/'moth-circuit.mp4'
    encoder = subprocess.Popen(
        ['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',
         f'{SIZE[0]}x{SIZE[1]}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','17',
         '-pix_fmt','yuv420p','-movflags','faststart',str(media)], stdin=subprocess.PIPE)
    for i in range(frames):
        quarter, tick = divmod(i, segment)
        fraction = max(0., (tick-wait)/(segment-wait))
        if wait:
            fraction = fraction*fraction*(3-2*fraction)
        angle = (quarter+fraction)*np.pi/2
        moving = stage.cast(flyers, angle)
        image = stage.wall_view(shadow, moving)
        assert encoder.stdin is not None
        encoder.stdin.write(image.tobytes())
        if i in sampled_frames:
            panels.append(image.resize((288, 216), Image.Resampling.LANCZOS))
        yy, xx = np.nonzero(moving)
        motion.append([i, np.rad2deg(angle), float(xx.mean()), float(yy.mean()), len(xx)])
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('FFmpeg failed to encode orbit')
    proof = stage.cast(flyers, 2*np.pi)
    assert np.array_equal(stage.cast(path[0][:len(flyers)]), stage.cast(path[-1][:len(flyers)]))
    board = Image.new('RGB', (288*4, 216*2), '#17131a')
    for i, panel in enumerate(panels):
        board.paste(panel, (i%4*288, i//4*216))
    board.save(args.out/'eight-angles.jpg', quality=95)
    report = {
        'inputs': [{'path': path.as_posix(),
                    'png_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in (moth, lantern)],
        'turns': [TURN]*4,
        'grid': GRID, 'one_orbit_per_cycle': True, 'frames': frames, 'fps': FPS,
        'detent_frames': wait, 'montage_source_frame_indices': sorted(sampled_frames),
        'mount_radius': args.radius, 'source_distance': args.distance,
        'lantern_crop_px': args.lantern_crop, 'source_z': args.source_z,
        'wall_center_z': args.center_z, 'wall_height': args.span, 'wall_y': args.wall,
        'moth_insert': ('point-ray fitted optical hull' if args.optical_fit else
                        'orthogonal hull' if args.dual_profile else 'bent plate'),
        'profile_widths': args.profile_widths,
        'filled_wing_contours': args.fill_profile,
        'optical_diagonal_padding_px': args.diagonal_padding if args.optical_fit else None,
        'optical_iou_at_eight_angles': optical_iou,
        'point_mapping_closed': True, 'continuous_end_raster_difference_pixels':
            int(np.count_nonzero(proof != stage.cast(flyers))),
        'moving_centroid_by_frame': motion,
        'render': 'fixed point source and planar wall, conservative projected voxel rectangles',
        'support': 'opaque inserts only, transparent cubies and hardware are not modeled',
    }
    (args.out/'study.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez_compressed(args.out/'cube.npz', stock=stock, moving_voxels=len(flyers))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--moth', default='moth-31045.png')
    parser.add_argument('--moth-file', type=Path)
    parser.add_argument('--lantern', default='lantern-31050.png')
    parser.add_argument('--lantern-crop', type=int, nargs=4, default=(0, 0, 250, 512))
    parser.add_argument('--radius', type=int, default=33)
    parser.add_argument('--distance', type=float, default=171.)
    parser.add_argument('--source-z', type=float, default=-35.)
    parser.add_argument('--center-z', type=float, default=42.)
    parser.add_argument('--span', type=float, default=210.)
    parser.add_argument('--wall', type=float, default=-103.)
    parser.add_argument('--dual-profile', action='store_true')
    parser.add_argument('--profile-widths', type=int, nargs=2)
    parser.add_argument('--fill-profile', action='store_true')
    parser.add_argument('--optical-fit', action='store_true')
    parser.add_argument('--diagonal-padding', type=int, default=7)
    parser.add_argument('--frames', type=int, default=96, choices=(48, 72, 96, 120, 144))
    parser.add_argument('--detent-frames', type=int, default=0)
    parser.add_argument('--archive-board', action='store_true')
    parser.add_argument('--archive-compare', type=Path, nargs='+')
    args = parser.parse_args()
    if args.archive_compare:
        paths = [path for directory in args.archive_compare
                 for motif in ('moth-', 'butterfly-') for path in directory.glob(f'{motif}*.png')]
        archive_board(paths, args.out/'archived-winged-stencils.jpg')
    elif args.archive_board:
        archive_board((*args.source.glob('moth-*.png'), *args.source.glob('lantern-*.png')),
                      args.out/'archived-stencils.jpg')
    else:
        run(args)
