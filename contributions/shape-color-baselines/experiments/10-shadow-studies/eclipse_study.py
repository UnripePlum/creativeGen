"""A bored cube, a rigid middle rotor, and an eclipse on one fixed wall."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy import ndimage


FPS = 24
SIZE = (720, 540)
OPEN_BORE = 1.122
RIM_BRIDGE = .052
LAYER_INTERVALS = ((-1.50, -.526), (-.486, .486), (.526, 1.50))


@dataclass(frozen=True)
class Motion:
    angle: float
    quarter: int
    event: str


@dataclass(frozen=True)
class Design:
    orbit: float = .64
    sun: float = .324


DEFAULT_DESIGN = Design()


def cross_section(x, z, slab, moon, design=DEFAULT_DESIGN):
    """Cross sections of an opaque cube separated into three thirds along Y."""
    square = (np.abs(x) <= 1.5) & (np.abs(z) <= 1.5)
    if slab == 0:
        return square & (np.hypot(x-design.orbit, z) >= design.sun+.032)
    if slab == 2:
        return square & (np.hypot(x-design.orbit, z) >= design.sun)
    rim = square & (np.hypot(x, z) >= OPEN_BORE)
    disk = np.hypot(x, z-design.orbit) <= moon
    arm = (np.abs(x) <= RIM_BRIDGE/2) & (z >= design.orbit+moon-.025) & (z <= OPEN_BORE+.030)
    return rim | disk | arm


def local_section(x, z, angle):
    """Map wall coordinates into the rotor before its positive Y turn."""
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    return c*x-s*z, s*x+c*z


def smooth(t):
    return t*t*(3-2*t)


def sequence():
    frames = []
    plans = ((90, 34, 20, 'approach', 'eclipse'),
             (180, 34, 12, 'release', 'daylight'),
             (270, 11, 1, 'reset', 'clear'),
             (360, 11, 0, 'return', 'clear'))
    frames.extend(Motion(0., 0, 'clear') for _ in range(20))
    for quarter, (end, count, hold, moving, resting) in enumerate(plans, start=1):
        frames.extend(Motion(end-90+90*smooth((i+1)/count), quarter-1, moving)
                      for i in range(count))
        frames.extend(Motion(float(end), quarter, resting) for _ in range(hold))
    return frames


class OpticalWall:
    """Collimated light along -Y is blocked by any opaque cross section."""

    def __init__(self, moon, size=SIZE, span=1.55, design=DEFAULT_DESIGN):
        self.moon = moon
        self.design = design
        width, height = size
        self.size = size
        self.span = span
        self.center = (design.orbit, 0.)
        y, x = np.indices((height, width), dtype=np.float32)
        self.x = self.center[0]+(x-width*.5+.5)*span/height
        self.z = self.center[1]-(y-height*.5+.5)*span/height
        lamp = np.hypot(self.x-.35, self.z) <= .95
        fixtures = (cross_section(self.x, self.z, 0, moon, design) |
                    cross_section(self.x, self.z, 2, moon, design))
        self.fixed_open = lamp & ~fixtures
        generator = np.random.default_rng(281195)
        noise = generator.normal(0, .48, self.x.shape)
        self.ambient = np.array([14., 18., 25.]) + noise[:, :, None]
        normalized = np.hypot(self.x-design.orbit, self.z)/design.sun
        self.lux = (1-.18*np.minimum(normalized, 1.4)**1.6)[:, :, None]*[239, 180, 101]

    def opening(self, angle, moon_only=False):
        x0, z0 = local_section(self.x, self.z, angle)
        if moon_only:
            moving = np.hypot(x0, z0-self.design.orbit) <= self.moon
        else:
            moving = cross_section(x0, z0, 1, self.moon, self.design)
        return self.fixed_open & ~moving

    def image(self, opening):
        direct = ndimage.gaussian_filter(opening.astype(np.float32), .7)
        scatter = ndimage.gaussian_filter(opening.astype(np.float32), 9.)
        field = self.ambient+self.lux*(.93*direct[:, :, None]+.07*scatter[:, :, None])
        return Image.fromarray(np.rint(field).clip(0, 255).astype(np.uint8))


def inspect_part(moon, design, n=256):
    t = (np.arange(n)+.5)*3/n-1.5
    x, z = np.meshgrid(t, t)
    counts = []
    for layer in range(3):
        section = cross_section(x, z, layer, moon, design)
        _, count = ndimage.label(section, ndimage.generate_binary_structure(2, 1))
        counts.append(count)
    return counts


def thumbnails(stage, samples, out):
    tile = (300, 225)
    sheet = Image.new('RGB', (4*tile[0], 2*tile[1]), '#141823')
    for i, angle in enumerate(samples):
        opening = stage.opening(angle)
        panel = stage.image(opening).resize(tile, Image.Resampling.LANCZOS)
        sheet.paste(panel, (i%4*tile[0], i//4*tile[1]))
    sheet.save(out, quality=95)


def run(moon, design, out):
    out.mkdir(parents=True, exist_ok=True)
    stage = OpticalWall(moon, design=design)
    frames = sequence()
    check_angles = [0, 25, 51, 72, 90, 108, 129, 180]
    thumbnails(stage, check_angles, out/'phase-study.jpg')
    components = inspect_part(moon, design)
    assert components==[1,1,1], 'The program found a floating optical part'
    position = np.array([(0.0,design.orbit),(-.112,.21),(.53,-.34)], dtype=np.float64)
    x, z = local_section(position[:,0], position[:,1], 360.)
    assert np.max(np.abs(position-np.column_stack((x,z))))<1e-12
    first = stage.opening(frames[0].angle)
    last = stage.opening(frames[-1].angle)
    assert np.array_equal(first, last)
    width, height = stage.size
    encoder = subprocess.Popen([
        'ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
        '-r',str(FPS),'-i','-','-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
        '-movflags','faststart',str(out/'eclipse.mp4')], stdin=subprocess.PIPE)
    previous_angle = None
    log = []
    opened = int(stage.fixed_open.sum())
    for frame in frames:
        if previous_angle != frame.angle:
            mask = stage.opening(frame.angle)
            centered_disk = stage.opening(frame.angle, moon_only=True)
            transmitted = int(mask.sum())
            other_stock = int((centered_disk & ~mask).sum())
            graphic = stage.image(mask)
            previous_angle = frame.angle
        if encoder.stdin is None:
            raise RuntimeError('FFmpeg did not open a video pipe')
        encoder.stdin.write(graphic.tobytes())
        log.append(dict(angle=frame.angle, event=frame.event, visible_pixels=transmitted,
                        fraction=transmitted/opened, support_shadow_pixels=other_stock))
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError('FFmpeg did not encode the eclipse preview')
    report = {
        'inputs': 'code-generated square slabs, circular bores, round occulter and radial tab',
        'size': stage.size, 'fps': FPS, 'frames': len(frames), 'quarter_turns': [(1,0,1)]*4,
        'sun_radius': design.sun, 'moon_radius': moon, 'rotor_bore_radius': OPEN_BORE,
        'orbit_radius': design.orbit, 'rotor_stock_connected_components': components[1],
        'projection': 'fixed collimated lamp, three opaque prism sections, fixed wall along -Y',
        'support': 'opaque radial tab and surrounding square rim included in every cast',
        'mechanics': 'three cubic thirds with a middle rotor, guide hardware unspecified',
        'full_aperture_pixels': opened, 'first_last_raster_diff': int((first != last).sum()),
        'minimum_lit_fraction': min(row['fraction'] for row in log),
        'maximum_support_shadow_fraction': max(row['support_shadow_pixels'] for row in log)/opened,
        'montage_angles': check_angles, 'motion': log,
    }
    (out/'study.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--moon-radius', type=float, default=.357)
    parser.add_argument('--sun-radius', type=float, default=DEFAULT_DESIGN.sun)
    parser.add_argument('--orbit-radius', type=float, default=DEFAULT_DESIGN.orbit)
    args = parser.parse_args()
    run(args.moon_radius, Design(args.orbit_radius,args.sun_radius), args.out)
