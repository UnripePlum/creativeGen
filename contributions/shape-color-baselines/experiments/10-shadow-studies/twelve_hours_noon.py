"""Select a small physical baffle for the noon leak using the measured wall rays."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from clock_cubies import SEGMENTS
from four_grid import CELLS, lattice, quarter
from twelve_hours import HOURS


def receiver_light(rays, weights, step, profile):
    blur = profile["screen_blur"]*step
    direct = 1.-np.clip(ndimage.gaussian_filter((~rays).astype(np.float32), blur, truncate=2.5)
                        /profile["screen_cutoff"], 0., 1.)
    return ndimage.gaussian_filter(direct*weights, profile["receiver_diffusion"]*step,
                                   truncate=2.5)


def footprints(posed, n, step, slope, side, dimension):
    points = posed - (n-1)/2
    if side:
        x, y = -points[:, 1], points[:, 0]
    else:
        x, y = points[:, 0], points[:, 1]
    sx, sz = slope
    cols = (x-y*sx+.86*n)*step
    rows = (.86*n-points[:, 2]+y*sz)*step
    rx, rz = .5*step*(1.+np.abs(slope))
    c0 = np.ceil(cols-rx).astype(int).clip(0,dimension)
    c1 = (np.floor(cols+rx).astype(int)+1).clip(0,dimension)
    r0 = np.ceil(rows-rz).astype(int).clip(0,dimension)
    r1 = (np.floor(rows+rz).astype(int)+1).clip(0,dimension)
    return r0, r1, c0, c1


def energy(weight, boxes):
    prefix = np.pad(weight.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    a, b, c, d = boxes
    return prefix[b,d]-prefix[a,d]-prefix[b,c]+prefix[a,c]


def noon_baffle(indices, metadata, calibration, plate, budget, collateral):
    n = metadata["n"]
    selected, profile = metadata["selected"], metadata["sky_profile"]
    slopes = np.tan(np.deg2rad(selected["tilt"]))
    sky, goals = (calibration[key] for key in ("sky_transmitted","sky_expected"))
    front = calibration["transmitted"]
    step = round((sky.shape[-1]-1)/(1.72*n))
    window_weights, sky_weights = (plate[key] for key in ("weights", "sky_weights"))
    noon = HOURS.index(12)
    noon_light = receiver_light(sky[noon], sky_weights, step, profile)
    low = profile["sky_levels"][0]
    labels, _ = ndimage.label(noon_light > low)
    labels_in_sun = np.unique(labels[goals[noon]])
    ghost = (labels != 0)&~np.isin(labels, labels_in_sun)
    if not np.any(ghost):
        raise ValueError("No separated light on the noon receiver")
    zone = ndimage.binary_dilation(ghost, iterations=round(step*1.8))
    remaining = sky[noon]*sky_weights*zone

    occupied = np.zeros((n,n,n), dtype=bool)
    occupied[tuple(indices.T)] = True
    shape = occupied.shape
    posed = lattice(n)
    for group in selected["route"][:noon]:
        posed = quarter(posed,n,group)
    bb = footprints(posed, n, step, slopes[1], True, len(noon_light))
    candidates = (energy(remaining, bb) > .01)&~occupied.ravel()
    points = lattice(n)[candidates]
    if not len(points):
        raise ValueError("No available material along the noon leak")

    posed = points
    penalties = np.zeros(len(points))
    for i, group in enumerate(selected["route"]):
        controls = footprints(posed, n, step, slopes[1], True, len(noon_light))
        visible = receiver_light(sky[i],sky_weights,step,profile)
        desired = sky[i]*sky_weights*(ndimage.binary_dilation(visible > low + .045, iterations=step))
        desired *= ~zone if i == noon else True
        penalties += energy(desired, controls) * (5. if i == noon else 1.)
        if i == noon:
            boxes = controls
        numeric = footprints(posed,n,step,slopes[0],False,len(noon_light))
        loss = np.zeros(front.shape[1:], dtype=np.float32)
        for k, window in enumerate(np.split(calibration["indices"],np.cumsum(calibration["counts"])[:-1])):
            digit = int(f"{HOURS[i]:02d}"[k//7])
            if "abcdefg"[k%7] in SEGMENTS[digit]:
                weights = window_weights.ravel()[window]
                loss.ravel()[window] = weights/(weights.sum()+1.e-12)*2400.
        penalties += energy(loss*front[i], numeric)
        posed = quarter(posed,n,group)

    shifts = np.concatenate((np.eye(3,dtype=int),-np.eye(3,dtype=int)))
    neighbors = points[:,None]+shifts
    local = points//(n//CELLS)
    attached = (neighbors//(n//CELLS)==local[:,None]).all(axis=2)
    neighbor_ids = np.ravel_multi_index(neighbors.clip(0,n-1).transpose(2,0,1),shape)
    total = float(remaining.sum())
    added=[]
    for _ in range(budget):
        benefit = energy(remaining, boxes)
        available = (occupied.ravel()[neighbor_ids]&attached).any(axis=1)&~occupied[tuple(points.T)]
        scores = np.where(available,benefit-collateral*penalties,-np.inf)
        pick = int(scores.argmax())
        if scores[pick] <= .001 or remaining.sum() < .004*total:
            break
        r0,r1,c0,c1 = (edge[pick] for edge in boxes)
        remaining[r0:r1,c0:c1] = 0.
        point = points[pick]
        added.append(point)
        occupied[tuple(point)] = True
    print(f"{len(added)} attached voxels, uncovered weighted noon rays {remaining.sum()/total:.3%}", flush=True)
    return np.argwhere(occupied), np.asarray(added)


def run(study, calibration, plate, output, budget, collateral):
    metadata = json.loads((study/"study.json").read_bytes())
    with np.load(study/"cube.npz") as cube, np.load(calibration) as cal, np.load(plate) as filters:
        indices, added = noon_baffle(cube["indices"],metadata,cal,filters,budget,collateral)
        goals = cube["goals"]
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output/"cube.npz",indices=indices,goals=goals)
    (output/"study.json").write_bytes((study/"study.json").read_bytes())
    (output/"baffle.json").write_text(json.dumps({"added": added.tolist()},indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("calibration",type=Path)
    parser.add_argument("plate",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--budget",type=int,default=72)
    parser.add_argument("--collateral",type=float,default=.55)
    run(**vars(parser.parse_args()))
