"""Export the exposed voxel faces and project their geometry onto the wall."""

from math import cos, radians, sin

import numpy as np


def export_obj(volume, path):
    occupied = volume[::-1].transpose(2, 1, 0)
    padded = np.pad(occupied, 1)
    shape = occupied.shape
    center = np.asarray(shape) // 2
    indices, faces = {}, []
    for axis in range(3):
        for direction in (-1, 1):
            slices = [slice(1, length + 1) for length in shape]
            slices[axis] = slice(1 + direction, shape[axis] + 1 + direction)
            exposed = occupied & ~padded[tuple(slices)]
            corners = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                offset = [0, 0, 0]
                offset[axis] = direction
                offset[(axis + 1) % 3] = a
                offset[(axis + 2) % 3] = b
                corners.append(offset)
            if direction < 0:
                corners.reverse()
            for origin in 2 * (np.argwhere(exposed) - center):
                faces.append([indices.setdefault(tuple(point), len(indices) + 1)
                              for point in origin + corners])
    with path.open("w", encoding="ascii", newline="\n") as out:
        out.write("# A Quarter Turn, exposed cubical surface, Z up, units are voxels\n")
        for point in indices:
            out.write("v " + " ".join(f"{coordinate / 2:g}" for coordinate in point) + "\n")
        for face in faces:
            out.write("f " + " ".join(map(str, face)) + "\n")


def read_obj(path):
    vertices, quads = [], []
    for line in path.read_text(encoding="ascii").splitlines():
        tag, *values = line.split()
        if tag == "v":
            vertices.append(tuple(map(float, values)))
        elif tag == "f":
            quads.append(tuple(int(v) - 1 for v in values))
    return np.array(vertices), np.array(quads, dtype=int)


def wall_shadow(vertices, faces, angle, height, width):
    """Rasterize the parallel projection of each exposed cubical face at pixel centers."""
    theta = radians(angle)
    columns = width // 2 + vertices @ [cos(theta), sin(theta), 0.0]
    rows = height // 2 - vertices[:, 2]
    eps = 1e-9
    left = np.maximum(0, np.ceil(columns[faces].min(axis=1) - eps).astype(int))
    right = np.minimum(width - 1, np.floor(columns[faces].max(axis=1) + eps).astype(int))
    top = np.maximum(0, np.ceil(rows[faces].min(axis=1) - eps).astype(int))
    bottom = np.minimum(height - 1, np.floor(rows[faces].max(axis=1) + eps).astype(int))
    shadow = np.zeros((height, width), dtype=bool)
    for start, end, first, last in zip(left, right, top, bottom):
        # Horizontal faces sit on half-integer rows. Vertical faces cover one row.
        if first <= last and start <= end:
            shadow[first:last + 1, start:end + 1] = True
    return shadow
