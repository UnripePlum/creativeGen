"""Fit small recognizable details in the whale without repainting the wall."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from beam_robustness import ray_pixels
from guarded_surface import photograph
from refine_parts import label_parts
from render import load_model
from search import depth_audit, lattice, metrics, poses, project


def rays(positions, size, tilt):
    return np.stack([ray_pixels(points, size, (*angle, 0.0))
                     for angle in ((0.0, 0.0), tilt) for points in positions])


def optical_grid(mapping, occupied, size):
    mask = np.zeros((len(mapping), size*size+1), dtype=bool)
    np.put_along_axis(mask, mapping[:, occupied], True, axis=1)
    return mask


def fit(grid, mapping, original, goal, permissible, size, additions):
    usable = np.take_along_axis(permissible, mapping, axis=1).all(0)
    sculpt = original & usable
    candidate = np.flatnonzero(usable & ~original)
    projection = mapping[:, candidate]
    preferred = np.array([1.0, 1.0, 0.57, 1.0, 1.0, 0.85])
    for step in range(additions):
        missing = goal & ~optical_grid(mapping, sculpt, size)
        gains = (np.take_along_axis(missing, projection, axis=1)*preferred[:, None]).sum(0)
        if not gains.any():
            break
        if step % 3 == 0:
            distance = ndimage.distance_transform_edt(~sculpt.reshape((size,)*3)).ravel()[candidate]
        viable = (gains > 0) & ~sculpt[candidate] & (distance <= 2.25)
        if not viable.any():
            break
        best = np.where(viable, gains-0.34*(distance-1), -np.inf).argmax()
        sculpt[candidate[best]] = True
    return grid[sculpt], sculpt


def photos(path, camera, tilt):
    info, world, groups, _, goals = load_model(
        path, 0.055, (900, 506), 1, 0.62, 'gallery',
        signed=True, tilt=tilt, protect_thin=True, soft_normals=True,
        framing=camera, cavity_strength=0.48)
    world.environment = 'patina'
    world.prepare_satin()
    world.prepare_canvas()
    return photograph(world, world.faces, world.normal, groups, info, goals)


def run(model, camera, out):
    info = json.loads(model.with_suffix('.json').read_bytes())
    size, tilt = info['n'], (0.65, 0.55)
    with np.load(model) as data:
        original, targets = [data[key].copy() for key in ('points', 'targets')]
    grid = lattice(size)
    visited = poses(grid, size, info['moves'])
    mapping = rays([visited[i] for i in info['checkpoints']], size, tilt)
    current = np.zeros(len(grid), dtype=bool)
    current[np.ravel_multi_index((original+size//2).T, (size,)*3)] = True
    neutral = optical_grid(mapping, current, size)
    chosen = [2, 5]
    y, x = np.indices((size, size))
    body = neutral[5, :-1].reshape((size, size))
    trim = targets[-1] & (x<=16) & (y>=9) & (y<=19)
    designs = (
        ('small eye', ((x-14)**2+(y-14.6)**2)<1.8**2, False),
        ('small eye and rounded head', ((x-14)**2+(y-14.6)**2)<1.8**2, True),
        ('long eye and rounded head', ((x-14)/2.55)**2+((y-14.8)/1.45)**2<1., True),
    )
    out.mkdir(parents=True, exist_ok=True)
    reference = photos(model, camera, tilt)
    sheet = Image.new('RGB', (1512, 313*(1+len(designs))), '#172427')
    labels = ImageDraw.Draw(sheet)
    results = []
    for index, (title, hole, round_head) in enumerate(designs, 1):
        goal = neutral.copy()
        for row in chosen:
            old = goal[row, :-1].reshape((size, size))
            if round_head:
                old |= trim
            old &= ~hole
        allowed = goal.copy()
        for row in chosen:
            old = allowed[row, :-1].reshape((size, size))
            old |= ndimage.binary_dilation(body)&~ndimage.binary_fill_holes(body)
            old &= ~hole
        points, state = fit(grid, mapping, current, goal, allowed, size, 80)
        joined = poses(points, size, info['moves'])
        wall = np.stack([project(joined[key], size) for key in info['checkpoints']])
        places, audit = depth_audit(points, size)
        masks = targets.copy()
        masks[-1] = (masks[-1] | trim if round_head else masks[-1]) & ~hole
        stem = out/f'whale-{index}'
        np.savez_compressed(stem, points=points, targets=masks, shadows=wall, depth_shadows=places)
        stem.with_suffix('.json').write_text(json.dumps(dict(info, depth_states=audit,
                                                          iou=metrics(wall, masks).tolist()),
                                                       indent=2), encoding='utf-8')
        pictures = photos(stem.with_suffix('.npz'), camera, tilt)
        matched = optical_grid(mapping, state, size)
        result = dict(name=title, subtracted=int((current&~state).sum()), added=int((state&~current).sum()),
                      grid_rays_lost=(goal&~matched).sum(1).tolist(), grid_rays_added=(matched&~goal).sum(1).tolist(),
                      rendered_overlap=metrics(np.stack([item[1] for item in pictures]),
                                               np.stack([item[1] for item in reference])).tolist(),
                      actual_hero_iou=[item[2] for item in pictures],
                      components=len(label_parts(points, size)))
        results.append(result)
        print(result, flush=True)
        labels.text((13, index*313+6), title, fill='#eae4d7')
        for j, (photo, _, _) in enumerate(pictures):
            sheet.paste(photo.resize((500, 281), Image.Resampling.LANCZOS), (j*504, index*313+24))
        pictures[-1][0].save(out/f'whale-{index}-wall.jpg', quality=95)
    labels.text((13, 6), 'Reef and Tides, original carve', fill='#eae4d7')
    for j, (photo, _, _) in enumerate(reference):
        sheet.paste(photo.resize((500, 281), Image.Resampling.LANCZOS), (j*504, 24))
    reference[-1][0].save(out/'whale-original-wall.jpg', quality=95)
    sheet.save(out/'whale-details.jpg', quality=94)
    (out/'detail-audit.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('camera', type=Path)
    parser.add_argument('out', type=Path)
    arguments = parser.parse_args()
    run(arguments.model, arguments.camera, arguments.out)
