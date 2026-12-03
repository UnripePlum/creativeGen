"""Flat-shaded axis-aligned boxes, in the Minecraft face-brightness order.

Contract
--------
``rasterize_boxes(parts, camera, yaw_deg, pivot_xy) -> (rgb, alpha)``.
``parts`` is a sequence of ``{origin, size, color}``. Each box is yawed about
``pivot_xy`` with ``rotate_points_about_z``, then drawn through the pinhole
``camera``. ``rgb`` is (3, H, W) and ``alpha`` is (H, W), both in [0, 1].
The top face keeps the part color. The two horizontal axes are darker, and the
bottom is darkest. Faces are painted far to near.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.object3d.cameras import CameraBatch
from shadowgen.object3d.pose import rotate_points_about_z

# Brightness of a face by its outward axis. Top is full, the two side axes differ, bottom is dim.
FACE_SHADE = {
    (0, 0, 1): 1.00,
    (0, 1, 0): 0.80,
    (0, -1, 0): 0.80,
    (1, 0, 0): 0.60,
    (-1, 0, 0): 0.60,
    (0, 0, -1): 0.50,
}

_CORNERS = (
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
)
_FACES = (
    ((4, 5, 6, 7), (0, 0, 1)),
    ((0, 3, 2, 1), (0, 0, -1)),
    ((0, 1, 5, 4), (0, -1, 0)),
    ((3, 7, 6, 2), (0, 1, 0)),
    ((0, 4, 7, 3), (-1, 0, 0)),
    ((1, 2, 6, 5), (1, 0, 0)),
)


def _corners(origin: Sequence[float], size: Sequence[float]) -> torch.Tensor:
    base = torch.tensor([list(origin)], dtype=torch.float32)
    extent = torch.tensor([list(size)], dtype=torch.float32)
    corners = torch.tensor(_CORNERS, dtype=torch.float32)
    return base + corners * extent


def _project(points: torch.Tensor, camera: CameraBatch) -> tuple[torch.Tensor, torch.Tensor]:
    if camera.model != "pinhole":
        raise ValueError("cube rasterizer expects a pinhole camera")
    ones = torch.ones(points.shape[0], 1)
    world = torch.cat([points, ones], dim=1)
    cam = (camera.viewmats[0] @ world.T).T[:, :3]
    depth = cam[:, 2]
    uv = cam[:, :2] / depth.clamp(min=1e-4).unsqueeze(-1)
    k = camera.Ks[0]
    pixels = uv * k[:2, :2].diag() + k[:2, 2]
    return pixels, depth


def rasterize_boxes(
    parts: Sequence[Mapping[str, Any]],
    camera: CameraBatch,
    yaw_deg: float,
    pivot_xy: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``rgb`` (3, H, W), ``alpha`` (H, W)."""
    size = camera.height
    faces: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
    for part in parts:
        corners = rotate_points_about_z(_corners(part["origin"], part["size"]), yaw_deg, pivot_xy)
        pixels, depth = _project(corners, camera)
        color = [int(round(float(v) * 255)) for v in part["color"]]
        for ids, normal in _FACES:
            if float(depth[list(ids)].min()) <= 1e-3:
                continue
            turned = rotate_points_about_z(torch.tensor([normal], dtype=torch.float32), yaw_deg, (0.0, 0.0))[0]
            axis = int(torch.argmax(turned.abs()))
            sign = 1 if float(turned[axis]) >= 0 else -1
            key = tuple(sign if i == axis else 0 for i in range(3))
            faces.append((float(depth[list(ids)].mean()), pixels[list(ids)].numpy(), (*color, key)))
    faces.sort(key=lambda item: item[0], reverse=True)

    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for _depth, poly, packed in faces:
        r, g, b, normal = packed
        shade = FACE_SHADE[normal]
        fill = (int(r * shade), int(g * shade), int(b * shade), 255)
        draw.polygon([tuple(p) for p in poly], fill=fill)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    rgb = torch.from_numpy(arr[..., :3]).permute(2, 0, 1).contiguous()
    alpha = torch.from_numpy(arr[..., 3]).contiguous()
    return rgb, alpha
