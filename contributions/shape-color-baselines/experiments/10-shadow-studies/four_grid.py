"""Fit 64 rigid cubies to the existing two-wall relay in half-integer coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from two_walls import BEAM_TILT, board, evaluate, score, stock_for
from search import rotate

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "runs/e10-shadow-studies/relay-63"
CELLS = 4


def lattice(n):
    return np.indices((n,)*3, dtype=np.int16).reshape(3,-1).T


def coordinates(indices, n):
    return indices.astype(np.float32) - (n - 1) / 2


def choose(indices, n, axis, layer):
    return indices[:, axis] // (n // CELLS) == layer


def quarter(indices, n, group):
    result = indices.copy()
    visited = np.zeros(len(indices), dtype=bool)
    for axis, layer, sign in group:
        hit = choose(indices, n, axis, layer)
        if np.any(visited & hit):
            raise ValueError("Turn groups need distinct simultaneous slabs")
        visited |= hit
        a, b = (axis + 1) % 3, (axis + 2) % 3
        if sign == 1:
            result[hit, a], result[hit, b] = n - 1 - indices[hit, b], indices[hit, a]
        else:
            result[hit, a], result[hit, b] = indices[hit, b], n - 1 - indices[hit, a]
    return result


def verify_turns():
    centers = lattice(CELLS)
    for axis in range(3):
        for layer in range(CELLS):
            for sign in (-1, 1):
                group = ((axis, layer, sign),)
                posed = quarter(centers, CELLS, group)
                turned = choose(centers, CELLS, axis, layer)
                assert turned.sum() == 16 and len(np.unique(posed, axis=0)) == 64
                np.testing.assert_array_equal(posed[~turned], centers[~turned])
                np.testing.assert_allclose(coordinates(posed[turned], CELLS),
                                           rotate(coordinates(centers[turned], CELLS), axis, sign*np.pi/2))
                for _ in range(3):
                    posed = quarter(posed, CELLS, group)
                np.testing.assert_array_equal(posed, centers)


def ray_indices(points, n, yaw):
    local = rotate(points, 2, np.deg2rad(yaw))
    xz = local[:, [0, 2]] - local[:, 1, None] * BEAM_TILT
    x = np.floor(n/2 + xz[:, 0]).astype(int).clip(0,n-1)
    y = np.floor(n/2 - xz[:, 1]).astype(int).clip(0,n-1)
    return y*n+x


def locations(indices, n, route, yaw):
    planes = []
    for group in ((), *route):
        indices = quarter(indices, n, group)
        points = coordinates(indices, n)
        planes.extend(ray_indices(points, n, angle) for angle in (0., yaw))
    return np.array(planes)


def template(goals, n):
    return np.stack([np.asarray(Image.fromarray(mask.astype(np.uint8)*255)
                                .resize((n,n), Image.Resampling.LANCZOS)) >= 128
                     for mask in goals])


def aperture(n):
    u,v = np.indices((n,n)) - (n - 1) / 2
    return (u*u+v*v <= (.433*n)**2).ravel()


def connected(mask, n):
    slot = n // CELLS
    volume = mask.reshape((n,)*3)
    result = np.zeros_like(volume)
    records = []
    for index in np.ndindex(CELLS, CELLS, CELLS):
        block = tuple(slice(k*slot, (k+1)*slot) for k in index)
        regions, count = ndimage.label(volume[block])
        counts = np.bincount(regions.ravel(), minlength=count+1)
        counts[0] = 0
        keep = int(counts.argmax())
        if keep:
            result[block] = regions == keep
        records.append(dict(slot=index, raw_regions=count, raw=int(counts.sum()), kept=int(counts[keep])))
    return result.ravel(), records


def routes(baseline, plan_count, rng):
    sheet = {0: (1,2), -1: (0,), 1: (3,)}
    yield tuple(tuple((axis, i, sign) for axis, layer, sign in group for i in sheet[layer])
                for group in baseline)
    while plan_count > 0:
        full = int(rng.integers(2))
        actions = []
        for i in range(2):
            axis = int(rng.integers(3))
            count = 4 if i==full else int(rng.choice((1,2,3,4), p=(.16,.31,.38,.15)))
            layers = sorted(rng.choice(4, count, replace=False).tolist())
            signs = rng.choice((-1,1), count).tolist()
            if count==4 and len(set(signs))==1:
                signs[1] *= -1
            actions.append(tuple((axis, layer, sign) for layer, sign in zip(layers,signs)))
        yield tuple(actions)
        plan_count -= 1


def test_route(indices, goals, n, route, yaw, trim=False):
    desired = goals.reshape(len(goals), -1)
    ray_map = locations(indices, n, route, yaw)
    stock = stock_for(desired, ray_map, True)
    visible = aperture(n)
    pre, _ = evaluate(stock, ray_map, desired, visible, n, True)
    if not trim:
        return score(pre, stock.mean(), True), route
    keep, cells = connected(stock, n)
    final, cast = evaluate(keep, ray_map, desired, visible, n, True)
    count = sum(cell["kept"] > 0 for cell in cells)
    return dict(route=route, cubies=count, score=float(score(final, keep.mean(), True)),
                iou=final.tolist(), untrimmed_iou=pre.tolist(),
                removed_voxels=int(stock.sum()-keep.sum()), voxels=int(keep.sum())), keep, cast, cells


def run(output, n, seeds, finalists):
    verify_turns()
    base = json.loads((CONTROL / "study.json").read_bytes())
    with np.load(CONTROL / "cube.npz") as result:
        goals = result["goals"]
    yaw = base["angle"]
    low = 28
    small, low_goals = lattice(low), template(goals, low)
    plans = tuple(dict.fromkeys(routes(base["selected"]["route"], seeds, np.random.default_rng(9964))))
    scored = [test_route(small, low_goals, low, route, yaw) for route in plans]
    selected = [route for _, route in sorted(scored, reverse=True)[:finalists]]
    selected = list(dict.fromkeys([plans[0], *selected]))
    indices, targets = lattice(n), template(goals, n)
    winner = None
    results = []
    for route in selected:
        data, stock, casts, cells = test_route(indices, targets, n, route, yaw, trim=True)
        results.append(data)
        rank = (data["cubies"], data["score"])
        if winner is None or rank > winner[0]:
            winner = rank, data, stock, casts, cells
    _, data, stock, casts, cells = winner
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "cube.npz", indices=indices[stock], goals=targets, casts=casts)
    board(output / "projection-study.jpg", base["names"], targets, casts)
    (output / "study.json").write_text(json.dumps(dict(
        baseline=str(CONTROL.relative_to(ROOT)), baseline_n=base["n"],
        baseline_iou=base["selected"]["iou"], source_masks=base["selected"]["sources"],
        n=n, layers=CELLS, yaw=yaw, searched=len(plans), finalists=results, selected=data,
        cells=cells), indent=2), encoding="utf-8")
    print(data, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", type=int, default=52)
    parser.add_argument("--routes", type=int, default=420)
    parser.add_argument("--finalists", type=int, default=14)
    args = parser.parse_args()
    if args.grid < 12 or args.grid % CELLS:
        parser.error("Grid size must be divisible by four and at least twelve")
    run(args.output, args.grid, args.routes, args.finalists)

