"""Inspect the same stock in two fixed light directions along a closed turn route."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from two_walls import light_disk, rays
from search import layer_mask, move, rotate


@dataclass(frozen=True)
class Frame:
    masks: tuple
    fraction: float


def projected_fields(points, n, directions):
    visible = light_disk(n, .433)
    return tuple(visible & ~np.bincount(rays(points, yaw, n), minlength=n*n)
                 .reshape(n, n).astype(bool) for yaw in directions)


def replay(points, n, turns, directions, samples=12):
    origin = points.copy()
    log = [Frame(projected_fields(points, n, directions), 0.)]
    for index, action in enumerate(turns):
        axis, layer, sign = action
        active = layer_mask(points, n, axis, layer)
        end = move(points, n, action)
        for i in range(1, samples+1):
            t = i / samples
            eased = t*t*(3-2*t)
            partial = points.astype(np.float32)
            partial[active] = rotate(points[active], axis, eased*sign*np.pi/2)
            if i == samples:
                partial = end
            log.append(Frame(projected_fields(partial, n, directions), index+t))
        points = end
    assert np.array_equal(points, origin), 'Route did not restore individual voxel positions'
    assert all(np.array_equal(a, b) for a, b in zip(log[0].masks, log[-1].masks))
    return log


def place(frame, size=260):
    outer = 36
    panel = Image.new('RGB', (size*2+outer*3, size+outer*2), '#141312')
    for index, (mask, color) in enumerate(zip(frame.masks, ('#ffcf96', '#9bd6e6'))):
        x = outer+(size+outer)*index
        y = outer
        field = Image.new('RGB', (size, size), '#1d1918')
        aperture = Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST)
        field.paste(color, (0, 0, size, size), aperture)
        panel.paste(field, (x, y))
        ImageDraw.Draw(panel).rectangle((x, y, x+size-1, y+size-1), outline='#36302a')
    return panel


def make_artifacts(log, out, holds):
    out.mkdir(parents=True, exist_ok=True)
    keys = [place(frame, 155) for frame in log if frame.fraction.is_integer()]
    width, height = keys[0].size
    board = Image.new('RGB', (width*2, height*((len(keys)+1)//2)), '#141312')
    for i, key in enumerate(keys):
        board.paste(key, (width*(i%2), height*(i//2)))
    board.save(out/'quarter-turns.jpg', quality=95)
    video = [place(frame).convert('P', palette=Image.Palette.ADAPTIVE) for frame in log[:-1]]
    durations = [holds.get(frame.fraction, 45) for frame in log[:-1]]
    video[0].save(out/'wordless-replay.gif', save_all=True, append_images=video[1:],
                  duration=durations, loop=0, disposal=2, optimize=False)


def run(source, out):
    study = json.loads((source/'study.json').read_bytes())
    route = [tuple(turn) for group in study['selected']['route'] for turn in group]
    turns = route + [(axis, layer, -sign) for axis, layer, sign in reversed(route)]
    with np.load(source/'cube.npz') as data:
        points = data['points']
    directions = (0., study['angle'])
    log = replay(points, study['n'], turns, directions)
    make_artifacts(log, out, {0.: 1250, float(len(route)): 1250})
    report = dict(source=source.as_posix(), turns=turns, closure='exact voxel restoration',
                  directions=directions, frame_count=len(log)-1,
                  original_stencil_iou=study['selected']['iou'])
    (out/'replay.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    run(args.source, args.out)
