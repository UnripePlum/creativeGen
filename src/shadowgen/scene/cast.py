"""Cast already-built faces onto the paper.

Contract
--------
``cast_shadow_faces(faces, light, gray, lift) -> faces`` for ``rasterize_faces``.
Each input face is ``(points (K, 3), color)``. The output polygon is those
points projected by ``shadow_xy``, lifted just above the paper. The union of
the polygons is the cast shadow. Nothing is warped to a target drawing.
"""

from __future__ import annotations

from typing import Sequence

import torch

from shadowgen.scene.faces import Face
from shadowgen.scene.shadow import shadow_xy
from shadowgen.scene.types import DirectionalLight


def cast_shadow_faces(
    faces: Sequence[Face], light: DirectionalLight, gray: float, lift: float
) -> list[Face]:
    color = (gray, gray, gray)
    out: list[Face] = []
    for points, _color in faces:
        xy = shadow_xy(points, light)
        lifted = torch.stack(
            [xy[:, 0], xy[:, 1], torch.full((points.shape[0],), lift, dtype=points.dtype)],
            dim=1,
        )
        out.append((lifted, color))
    return out
