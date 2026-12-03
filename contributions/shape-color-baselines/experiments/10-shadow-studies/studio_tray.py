"""Render all 27 source cubies in a tray using the same software rasterizer."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from studio_contact import Bench, CONTROL, ROOT
from render import e04, load_model

SIZE = (1272, 418)
STEP = 117
PANEL_START = np.array((71, 519, 967))


def check_source_components(path, slot):
    """Count connected occupied voxel regions in each original lattice position."""
    with np.load(path) as source:
        points = source["points"]
    n = slot * 3
    grid = (points + n // 2) // slot
    local = (points + n // 2) % slot
    result = []
    for piece in np.ndindex(3, 3, 3):
        occupied = local[(grid == piece).all(axis=1)]
        field = np.zeros((slot,) * 3, dtype=bool)
        field[tuple(occupied.T)] = True
        _, count = ndimage.label(field)
        if count != 1:
            raise RuntimeError(f"Source slot {piece} has {count} connected occupied regions")
        result.append(dict(slot=[int(v) - 1 for v in piece], voxels=len(occupied), connected_regions=count))
    return result


def draw(output):
    source = CONTROL / "cut-cube.npz"
    desc, model, tags, _, _ = load_model(
        source, .10, (160, 120), 1, .76, "gallery", signed=True, penumbra=.29,
        tilt=(.65, .55), protect_thin=True, soft_normals=True)
    slot = desc["n"] // 3
    pieces = tags // slot
    pigment = np.sum(pieces, axis=1) % 2
    pigment[(pieces == (-1, -1, 1)).all(axis=1)] = 2
    scene = Bench(model.n, model.faces, model.normal, pigment, (160, 120), 1, "gallery")
    scene.camera_angles(-41., 32.)
    # Three z slices, each laid out in its original x/y lattice order.
    columns, rows, panels = (pieces + 1).T
    projected = (model.faces - tags[:, None, :]) @ scene.basis
    projected[:, :, 0] = PANEL_START[panels, None] + columns[:, None] * STEP + 3.15 * projected[:, :, 0]
    projected[:, :, 1] = 92 + rows[:, None] * STEP - 3.15 * projected[:, :, 1]
    depth, index = e04.rasterize(projected.reshape(-1, 3), scene.tri, *SIZE)
    visible = np.isfinite(depth)
    ids = np.unique(pieces[index[visible] // 2], axis=0)
    if len(ids) != 27:
        raise RuntimeError("At least one piece is missing from the tray render")

    canvas = np.empty((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    canvas[:] = (25, 30, 39)
    canvas[:, 408:415] = (41, 47, 54)
    canvas[:, 856:863] = (41, 47, 54)
    canvas[visible] = scene.shade_material(model.normal, index, visible, depth, None)
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(output / "27-piece-tray.png")
    data = check_source_components(source, slot)
    (output / "27-piece-tray.json").write_text(json.dumps(dict(
        visible_piece_count=len(ids), pieces=data, source=str(source.relative_to(ROOT))),
        indent=2), encoding="utf-8")
    print(f"{len(ids)} visible pieces. Each source slot has one connected voxel region.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.output)

