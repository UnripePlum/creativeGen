"""Repair visible holes and specks by making actual changes to the moving parts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from refine_parts import label_parts
from search import coverage, depth_audit, lattice, metrics, pixel_ids, poses


def keep_components(mask, minimum):
    labels, _ = ndimage.label(mask, np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return sizes[labels] >= minimum


def guide_masks(targets, radius, minimum):
    guide = []
    for target in targets:
        core = keep_components(target, minimum)
        yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
        closed = ndimage.binary_closing(core, xx**2 + yy**2 <= radius**2)
        interior = ndimage.binary_fill_holes(closed) & ~closed
        guide.append((closed | (interior & ~keep_components(interior, 18))) | core)
    return np.stack(guide)


def evaluate(shadows, original, guide):
    fidelity = metrics(shadows, original)
    guide_iou = metrics(shadows, guide)
    specks = np.array([np.count_nonzero(shape & ~keep_components(shape, 11)) for shape in shadows])
    holes = np.array([np.count_nonzero(ndimage.binary_fill_holes(shape) & ~shape) for shape in shadows])
    return dict(iou=fidelity.tolist(), guide_iou=guide_iou.tolist(), speck_pixels=specks.tolist(),
                hole_pixels=holes.tolist(), score=float(guide_iou.mean() + .65*guide_iou.min()
                   - .9*np.mean(specks/guide.sum(axis=(1, 2))) - .16*np.mean(holes/guide.sum(axis=(1, 2)))))


def repair(path, out, radius, minimum, budget, steps):
    info = json.loads(path.with_suffix(".json").read_bytes())
    with np.load(path) as data:
        initial, targets = data["points"], data["targets"]
    n = info["n"]
    full = lattice(n)
    course = poses(full, n, info["moves"])
    ids = np.stack([pixel_ids(course[p], n) for p in info["checkpoints"]])
    guide = guide_masks(targets, radius, minimum)
    accepts = np.take_along_axis(guide.reshape(len(guide), -1), ids, axis=1)
    enabled = np.zeros(n**3, dtype=bool)
    enabled[np.ravel_multi_index((initial + n//2).T, (n,)*3)] = True
    original = evaluate(coverage(ids, enabled, n), targets, guide)
    floors = np.array(original["iou"]) - budget
    value = original
    trace = []

    for _ in range(steps):
        current = coverage(ids, enabled, n)
        alternatives = []
        for pose, shadow in enumerate(current):
            detached = shadow & ~keep_components(shadow, 11)
            excess = shadow & ~guide[pose]
            for selection, cap in ((detached, 9), (excess, 4)):
                labels, count = ndimage.label(selection, np.ones((3, 3), dtype=bool))
                chunks = sorted(range(1, count+1), key=lambda i: -(labels == i).sum())
                for i in chunks[:cap]:
                    removal = (labels == i).ravel()[ids[pose]]
                    if np.count_nonzero(enabled & removal):
                        alternatives.append((f"trim pose {pose}", enabled & ~removal))

        within = np.take_along_axis(current.reshape(len(guide), -1), ids, axis=1)
        # Add only contiguous geometry, prioritizing one voxel that fills several views.
        volume = enabled.reshape((n,)*3)
        near = ndimage.binary_dilation(volume, ndimage.generate_binary_structure(3, 1)).ravel()
        recover = ((~within) & accepts).sum(axis=0)
        good = near & ~enabled & ((accepts | within).all(axis=0)) & (recover > 0)
        if np.any(good):
            alternatives.append(("fill adjacent material", enabled | good))

        best = None
        for name, mask in alternatives:
            seen = coverage(ids, mask, n)
            score = evaluate(seen, targets, guide)
            if np.any(np.array(score["iou"]) < floors) or score["score"] <= value["score"] + 1e-6:
                continue
            if best is None or score["score"] > best[2]["score"]:
                best = name, mask, score
        if best is None:
            break
        name, enabled, value = best
        trace.append(dict(operation=name, voxels=int(enabled.sum()), **value))

    geometry = full[enabled]
    masks = coverage(ids, enabled, n)
    stack, audit = depth_audit(geometry, n)
    info.update(iou=value["iou"], voxels=len(geometry), depth_states=audit,
                components=len(label_parts(geometry, n)), repair_before=original, repair_after=value,
                repair_radius=radius, repair_minimum=minimum, repair_budget=budget, repair_trace=trace)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    np.savez_compressed(out, points=geometry, targets=targets, guides=guide, shadows=masks,
                        depth_shadows=stack)
    print(json.dumps(dict(before=original, after=value, operations=len(trace), components=info["components"])),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--minimum", type=int, default=10)
    parser.add_argument("--budget", type=float, default=.02)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    repair(args.model, args.out, args.radius, args.minimum, args.budget, args.steps)
