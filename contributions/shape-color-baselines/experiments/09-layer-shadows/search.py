"""Fit three generated shadow targets with rigid, independently turning thirds."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/e09-layer-shadows"
sys.path.insert(0, str(ROOT / "experiments/01-shadow-pilot"))
from geometry import extract_mask

SUBJECTS = ("boat", "wave", "lighthouse")
FRONT = (1, -1, 1)
REAR = (1, 1, 1)
TOP = (2, 1, 1)
SIDE = (0, 1, 1)
RECIPES = {
    "front-rear": (FRONT, REAR),
    "front-rear-reverse": (FRONT, (1, 1, -1)),
    "front-rear-top": (FRONT, REAR, TOP),
    "front-rear-side": (FRONT, REAR, SIDE),
    "front-top": (FRONT, TOP),
    "front-bottom": (FRONT, (2, -1, 1)),
    "front-side": (FRONT, SIDE),
    "front-side-reverse": (FRONT, (0, 1, -1)),
    "front-middle": (FRONT, (1, 0, 1)),
    "rear-front": (REAR, FRONT),
    "top-front-rear": (TOP, FRONT, REAR),
}


def layer_mask(points, n, axis, layer):
    half = n // 2
    return (np.floor((points[:, axis] + half + .5) / (n // 3)).astype(int) - 1) == layer


def rotate(points, axis, angle):
    a, b = (axis + 1) % 3, (axis + 2) % 3
    result = points.astype(np.result_type(points.dtype, np.float32), copy=True)
    c, s = np.cos(angle), np.sin(angle)
    result[:, a] = c * points[:, a] - s * points[:, b]
    result[:, b] = s * points[:, a] + c * points[:, b]
    return result


def move(points, n, action):
    axis, layer, sign = action
    moved = layer_mask(points, n, axis, layer)
    result = points.copy()
    result[moved] = np.rint(rotate(points[moved], axis, sign * np.pi / 2)).astype(points.dtype)
    return result


def lattice(n):
    return np.indices((n, n, n), dtype=np.int16).reshape(3, -1).T - n // 2


def pixel_ids(points, n):
    return (n // 2 - points[:, 2].astype(np.int32)) * n + points[:, 0] + n // 2


def project(points, n):
    return np.bincount(pixel_ids(points, n), minlength=n*n).reshape(n, n) > 0


def poses(points, n, recipe):
    positions = [points]
    for action in recipe:
        positions.append(move(positions[-1], n, action))
    return positions


def measured_poses(positions):
    return [positions[0], positions[1], positions[-1]]


def configuration_checks(n):
    coords = lattice(n)
    enumerated = np.arange(len(coords))
    for axis, layer, sign in product(range(3), (-1, 0, 1), (-1, 1)):
        action = (axis, layer, sign)
        moved = move(coords, n, action)
        permutation = np.ravel_multi_index((moved + n // 2).T, (n,)*3)
        assert np.array_equal(np.sort(permutation), enumerated)
        assert np.array_equal(move(moved, n, (axis, layer, -sign)), coords)
        assert np.array_equal(poses(coords, n, [action]*4)[-1], coords)
        assert np.count_nonzero(np.any(moved != coords, axis=1)) > 0
    assert not np.array_equal(poses(coords, n, [FRONT, TOP])[-1],
                              poses(coords, n, [TOP, FRONT])[-1])


def read_targets(n):
    pools, rejected = [], []
    for subject in SUBJECTS:
        pool = []
        paths = [p for pool in (OUT/"raw",OUT/"icons"/"raw") for p in pool.glob(f"{subject}-*.png")]
        for path in sorted(paths):
            try:
                with Image.open(path) as image:
                    mask, _ = extract_mask(image)
            except ValueError as error:
                rejected.append([path.name, str(error)])
                continue
            cut = Image.fromarray(mask)
            cut = cut.crop(cut.getbbox()).convert("L")
            for fit in (.78, .92):
                factor = fit*n / max(cut.size)
                width, height = (max(1, round(d * factor)) for d in cut.size)
                small = np.asarray(cut.resize((width, height), Image.Resampling.LANCZOS)) >= 128
                grid = np.zeros((n,n), bool)
                y, x = (n-height)//2, (n-width)//2
                grid[y:y+height, x:x+width] = small
                if np.count_nonzero(grid) > .05*n*n:
                    pool.append((f"{path.stem}@{fit:.2f}", grid))
        if not pool:
            raise ValueError(f"No usable silhouette for {subject}")
        pools.append(pool)
    return pools, rejected


def pattern_table(points, n, recipe):
    by_pose = measured_poses(poses(points, n, recipe))
    patterns = np.stack([pixel_ids(p, n) for p in by_pose], axis=1)
    ids, inverse = np.unique(patterns, axis=0, return_inverse=True)
    return ids.T.copy(), inverse


def metrics(shadows, targets):
    return np.array([np.count_nonzero(shadow & target) / np.count_nonzero(shadow | target)
                     for shadow, target in zip(shadows, targets)])


def coverage(indices, enabled, n):
    count = len(indices)
    masks = np.zeros((count, n*n), dtype=bool)
    for result, pixels in zip(masks, indices):
        result[pixels[enabled]] = True
    return masks.reshape(count, n, n)


def fit_exact(indices, targets, n):
    allowed = np.stack([m.ravel()[ids] for m, ids in zip(targets, indices)])
    enabled = allowed.all(axis=0)
    return enabled, coverage(indices, enabled, n), allowed


def fit_relaxed(indices, allowed, enabled, targets, n, budget):
    """Accept a bounded number of off-target pixels to recover missing structure."""
    counts = targets.sum(axis=(1, 2))
    maximum = np.ceil(counts*budget).astype(int)
    count = len(indices)
    flat = coverage(indices, enabled, n).reshape(count,-1)
    false_on = np.zeros(count, dtype=int)
    for _ in range(int(counts.sum())):
        newly_covered = ~np.take_along_axis(flat, indices, axis=1)
        reward = (newly_covered & allowed) / counts[:, None]
        penalty = newly_covered & ~allowed
        actual_penalty = penalty / counts[:, None]
        score = (reward - .85*actual_penalty).sum(axis=0)
        score[enabled | np.any(penalty & (false_on[:, None]>=maximum[:, None]), axis=0)] = -1
        best = int(np.argmax(score))
        if score[best] <= 0:
            break
        enabled[best] = True
        false_on += penalty[:, best]
        flat[np.arange(count), indices[:, best]] = True
    return enabled


def fit_relaxed_incremental(indices, allowed, enabled, targets, n, budget):
    """Maintain the same greedy coverage score using each ray's reverse index."""
    counts=targets.sum(axis=(1,2))
    maximum=np.ceil(counts*budget).astype(int)
    flat=coverage(indices,enabled,n).reshape(len(indices),-1)
    weight=np.where(allowed,1.0,-.85)/counts[:,None]
    uncovered=~np.take_along_axis(flat,indices,axis=1)
    score=(weight*uncovered).sum(axis=0)
    score[enabled]=-np.inf
    sorted_ids=np.argsort(indices,axis=1)
    boundaries=np.array([np.searchsorted(row[order],np.arange(n*n+1))
                         for row,order in zip(indices,sorted_ids)])
    false_on=np.zeros(len(indices),dtype=int)
    for _ in range(int(counts.sum())):
        best=int(np.argmax(score))
        if score[best]<=1e-12:
            break
        enabled[best]=True
        score[best]=-np.inf
        for state,pixel in enumerate(indices[:,best]):
            if flat[state,pixel]:
                continue
            flat[state,pixel]=True
            lo,hi=boundaries[state,pixel:pixel+2]
            members=sorted_ids[state,lo:hi]
            score[members]-=weight[state,best]
            if not allowed[state,best]:
                false_on[state]+=1
                if false_on[state]==maximum[state]:
                    score[~flat[state,indices[state]]&~allowed[state]]=-np.inf
    return enabled


def depth_audit(points, n):
    shadows = []
    for state in product(range(4), repeat=3):
        transformed = points
        for offset, turns in enumerate(state):
            for _ in range(turns):
                transformed = move(transformed, n, (1, offset-1, 1))
        shadows.append(project(transformed, n))
    masks = np.stack(shadows)
    unique = len({mask.tobytes() for mask in masks})
    rotation_classes = len({min(np.rot90(mask,k).tobytes() for k in range(4)) for mask in masks})
    nearest = min(np.count_nonzero(a ^ b) for i, a in enumerate(masks) for b in masks[:i])
    return masks, dict(states=len(masks), unique=unique, rotation_classes=rotation_classes,
                       nearest_pixel_difference=nearest)


def contact_sheet(targets, shadows, n, names, path, subjects=SUBJECTS):
    panel = 230
    sheet = Image.new("RGB", (len(names)*panel+32, 2*panel+97), "#181d24")
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 12), "SDXL TARGETS / RIGID MESH PROJECTIONS", fill="#dfc09b")
    for row, images in enumerate((targets, shadows)):
        for col, (mask, name) in enumerate(zip(images, names)):
            image = Image.fromarray(np.where(mask, 25, 232).astype(np.uint8))
            image = image.resize((panel-8, panel-8), Image.Resampling.NEAREST).convert("RGB")
            x, y = 16+col*panel, 40+row*(panel+16)
            sheet.paste(image, (x,y))
            draw.text((x+2,y+panel-4), name if row==0 else f"Projected {subjects[col]}",
                      fill="#f5e2c5")
    sheet.save(path)


def solve(n, destination):
    configuration_checks(n)
    points = lattice(n)
    pools, rejected = read_targets(n)
    candidates, tables = [], {}
    for name, recipe in RECIPES.items():
        indices, inverse = pattern_table(points, n, recipe)
        tables[name] = (indices, inverse)
        for selections in product(*pools):
            labels, targets = zip(*selections)
            targets = np.stack(targets)
            _, observed, _ = fit_exact(indices, targets, n)
            iou = metrics(observed, targets)
            candidates.append((float(iou.min()), float(iou.mean()), name, labels, targets))
        print(name, len(indices[0]), "projection tuples", flush=True)
    ordered = sorted(candidates, key=lambda row: row[:2], reverse=True)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "exact-search.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["min_iou", "mean_iou", "recipe", *SUBJECTS])
        for low, avg, name, labels, _ in ordered:
            writer.writerow([low, avg, name, *labels])
    # Compare the leading recipes as well as the global leaders before adding any false pixels.
    selected = list(ordered[:14])
    for name in RECIPES:
        best_for_recipe = next(row for row in ordered if row[2] == name)
        if not any(row[2:4] == best_for_recipe[2:4] for row in selected):
            selected.append(best_for_recipe)
    alternatives = []
    for low, avg, name, labels, targets in selected:
        indices, inverse = tables[name]
        enabled, _, allowed = fit_exact(indices, targets, n)
        for budget in (0, .06, .13):
            fitted = (enabled.copy() if budget==0 else
                      fit_relaxed(indices, allowed, enabled.copy(), targets, n, budget))
            use = points[fitted[inverse]]
            observed = np.stack([project(p, n) for p in measured_poses(poses(use,n,RECIPES[name]))])
            iou = metrics(observed,targets)
            contrast = min(np.count_nonzero(a ^ b) / np.count_nonzero(a | b)
                           for i,a in enumerate(observed) for b in observed[:i])
            alternatives.append(dict(geometry=use, targets=targets, shadows=observed, recipe=name,
                                     labels=labels, iou=iou.tolist(), score=float(iou.min()),
                                     mean=float(iou.mean()), contrast=contrast, budget=budget))
    alternatives.sort(key=lambda row:(row["score"],row["mean"],row["contrast"]), reverse=True)
    serial = lambda row:{key:value for key,value in row.items()
                         if key not in ("geometry","targets","shadows")}
    (destination / "alternatives.json").write_text(json.dumps([serial(a) for a in alternatives],indent=2),
                                                    encoding="utf-8")
    preferred = next(a for a in alternatives if RECIPES[a["recipe"]][:2] in ((FRONT,REAR),(FRONT,(1,1,-1))))
    best = alternatives[0]
    for name, row in (("strongest",best),("front-rear",preferred)):
        points = row["geometry"]
        stack, audit = depth_audit(points,n)
        original, original_audit = np.logical_and.reduce(row["targets"]), {}
        original_audit["unchanged_shadow_iou"] = metrics(np.repeat(original[None],3,axis=0),row["targets"]).tolist()
        meta = dict(**serial(row), n=n, moves=RECIPES[row["recipe"]], voxel_count=len(points),
                    states=audit, baseline=original_audit, mask_counts=[len(p) for p in pools],
                    exact_trials=len(ordered), rejected=rejected)
        np.savez_compressed(destination/f"{name}.npz", points=points, targets=row["targets"],
                            shadows=row["shadows"], depth_shadows=stack)
        (destination/f"{name}.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        contact_sheet(row["targets"],row["shadows"],n,row["labels"],destination/f"{name}-targets.png")
        print(name, row["recipe"], row["labels"], row["iou"], audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=45)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.grid < 9 or args.grid % 6 != 3:
        parser.error("Use an odd multiple of three of at least 9")
    solve(args.grid, args.out or OUT/f"grid-{args.grid}")
