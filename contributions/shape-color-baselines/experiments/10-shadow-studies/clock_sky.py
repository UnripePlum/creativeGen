"""Fit a sunrise and moonrise to the same opaque clock rotor."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from clock_cubies import CENTER, HAND_RADIUS, SIZE, hand_cutout
from clock_sand import cast

WIDTH = .149
SKY = .380
TRACK = .128
HORIZON = -.051


def sky(x, z):
    return (abs(x) < WIDTH) & (z >= 0.) & (z < SKY)

def aperture(x, z, arc, radius):
    # A fixed mask blocks leakage outside the path shared by sun and moon.
    positions = np.linspace(-TRACK, TRACK, 181)
    heights = HORIZON + arc * np.cos(np.pi * positions / (2*TRACK))
    x_samples = np.linspace(-WIDTH, WIDTH, 401)
    distance = x_samples[:, None] - positions
    clearance = radius * 1.18
    rise = np.sqrt(np.maximum(clearance**2 - distance**2, 0.))
    valid = np.abs(distance) < clearance
    lower = np.min(np.where(valid, heights-rise, SKY), axis=1)
    upper = np.max(np.where(valid, heights+rise, 0.), axis=1)
    return sky(x, z) & (z >= np.interp(x, x_samples, lower)) & (z <= np.interp(x, x_samples, upper))


def celestial(x, z, progress, arc, radius):
    cycle = progress % 4.
    day = cycle < 2.
    phase = (cycle % 2.) / 2.
    dx = x - 2*TRACK*(phase - .5)
    dz = z - HORIZON - arc * np.sin(np.pi * phase)
    if day:
        return dx * dx + dz * dz < radius**2
    radius = radius * 1.15
    disk = dx * dx + dz * dz < radius**2
    bite = (dx - radius * .55)**2 + (dz - radius * .16)**2 < (radius * .86)**2
    return disk & ~bite


def clock_masks():
    yy, xx = np.ogrid[:SIZE, :SIZE]
    open_center = (xx-CENTER)**2 + (yy-CENTER)**2 <= (HAND_RADIUS+3)**2
    return np.asarray(hand_cutout(5))>0, open_center


def carved(time_steps, arc, radius, pad):
    n = 171
    _, middle = clock_masks()
    opening = ndimage.binary_dilation(np.asarray(middle) > 0)
    base = np.asarray(Image.fromarray(opening.astype("uint8") * 255)
                      .resize((n, n), Image.Resampling.BOX)) == 0
    pixel = (np.arange(n) + .5) / n - .5
    x, z = np.meshgrid(pixel, -pixel)
    y = np.linspace(-.154, .154, 47)
    local = y[:, None, None]
    volume = np.repeat(base[None], len(y), axis=0)
    for t in np.linspace(0., 2., time_steps, endpoint=False):
        angle = np.pi + t * np.pi / 2
        height = z * np.cos(angle) + x * np.sin(angle)
        lit = np.zeros(volume.shape, dtype=bool)
        for shift in (0., -pad, pad):
            lit |= celestial(local, height+shift, t, arc, radius) & sky(local, height+shift)
            lit |= celestial(local, -height+shift, t + 2, arc, radius) & sky(local, -height+shift)
        volume &= ~lit
    volume[0] = base
    volume[-1] = base
    labels, _ = ndimage.label(volume)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    kept = labels == counts.argmax()
    assert np.array_equal(kept[0], base) and np.array_equal(kept[-1], base)
    return kept, y


def stop_leaks(volume, y, arc, radius, price):
    # Restore some of the removed material where it blocks stray rays
    # at several angles with less loss inside the intended silhouettes.
    n = volume.shape[-1]
    rows, cols = (axis.ravel()-n//2 for axis in np.indices((n, n)))
    samples = 2*n+1
    heights = (n-np.arange(samples))/(2*n)
    turns = np.arange(80)/20
    angles = np.pi+turns*np.pi/2
    cosine, sine = np.cos(angles[:, None]), np.sin(angles[:, None])
    coordinates = 2*(rows*cosine-cols*sine)+n
    half_width = np.abs(cosine)+np.abs(sine)
    limits = np.ceil(coordinates-half_width-1e-6).astype(int)
    target_rows = limits[...,None]+np.arange(3)
    valid = (target_rows>=0)&(target_rows<samples)&(
        target_rows<=coordinates[...,None]+half_width[...,None]+1e-6)
    ray_ids = (np.arange(len(turns))[:,None,None]*samples+np.where(valid,target_rows,0))
    sky_gate = aperture(y[None, :], heights[:, None], arc, radius)
    goals = np.stack([celestial(y[None,:], heights[:,None], t, arc, radius) for t in turns])
    result = volume.copy()
    for i,cross_section in enumerate(result[1:-1], 1):
        opaque = cross_section.ravel().copy()
        candidates = np.flatnonzero(~opaque & volume[0].ravel())
        if not candidates.size:
            continue
        directions = ray_ids[:,candidates]
        in_bounds = valid[:,candidates]
        current = np.zeros(len(turns)*samples,dtype=bool)
        current[ray_ids[:,opaque][valid[:,opaque]]] = True
        intended = goals[:,:,i] & sky_gate[:,i]
        inner = np.stack([ndimage.distance_transform_edt(row) for row in intended])
        outer = np.stack([ndimage.distance_transform_edt(~row) for row in intended])
        weights = np.where(intended,-price*(2.+.5*inner),1.+.4*np.minimum(outer,20))
        weights *= sky_gate[:,i]
        weights = weights.ravel()
        for _ in range(36):
            benefit = ((weights*(~current))[directions]*in_bounds).sum(axis=(0,2))
            best = np.argmax(benefit)
            if benefit[best] <= 0:
                break
            cross_section.ravel()[candidates[best]] = True
            current[directions[:,best][in_bounds[:,best]]] = True
    # Added occluders must be anchored to the same solid layer.
    labels,_ = ndimage.label(result)
    return labels==labels[0,0,0]


def draw_masks(volume, y, arc, radius):
    axis = (np.arange(volume.shape[-1]) + .5) / volume.shape[-1] - .5
    z = -axis[:, None]
    x = y[None, :]
    gate = aperture(x, z, arc, radius)
    phases = np.arange(0., 4., .25)
    scores = []
    canvas = Image.new("RGB", (960, 448), (25, 34, 44))
    for i, t in enumerate(phases):
        actual = ~cast(volume, t) & gate
        target = celestial(x, z, t, arc, radius) & gate
        scores.append(float((actual & target).sum() / max(1, (actual | target).sum())))
        panel = np.full((*gate.shape, 3), (29, 39, 49), dtype=np.uint8)
        panel[gate] = (36, 49, 64)
        panel[actual] = (255, 202, 113) if t < 2 else (186, 214, 237)
        panel = Image.fromarray(panel[:len(z)//2+1]).resize((105, 195), Image.Resampling.NEAREST)
        canvas.paste(panel, ((i % 8) * 120 + 7, (i // 8) * 224 + 12))
    return canvas, scores


def experiment(output):
    output.mkdir(parents=True, exist_ok=True)
    for i, (steps, arc, radius, pad) in enumerate(((24, .27, .039, .003), (24, .30, .043, .004),
                                                  (32, .24, .043, .002), (48, .30, .047, .003))):
        volume, y = carved(steps, arc, radius, pad)
        img, scores = draw_masks(volume, y, arc, radius)
        print(i, np.round(scores, 2), flush=True)
        img.save(output / f"cast-{i}.png")
        np.savez_compressed(output / f"sky-{i}.npz", volume=volume, centers=y, lit=True, arc=arc, radius=radius)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--polish", type=Path)
    args = parser.parse_args()
    if args.polish is None:
        experiment(args.output)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        with np.load(args.polish) as data:
            volume, y, arc, radius = (data[k] for k in ("volume", "centers", "arc", "radius"))
        arc, radius = float(arc), float(radius)
        for i, price in enumerate((1.3, 2.2, 3.5)):
            improved = stop_leaks(volume, y, arc, radius, price)
            board, scores = draw_masks(improved, y, arc, radius)
            print(price, np.round(scores,2), flush=True)
            board.save(args.output/f"cast-{i}.png")
            np.savez_compressed(args.output/f"sky-{i}.npz", volume=improved,
                                centers=y, arc=arc, radius=radius, lit=True)
