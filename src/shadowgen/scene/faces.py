"""Paint convex faces through one pinhole camera.

Contract
--------
``project_world(points, camera) -> (pixels (N, 2), depth (N,))``. ``points`` are world
xyz. The camera is OpenCV (x right, y down, z forward).
``rasterize_faces(faces, camera) -> (rgb (3, H, W), alpha (H, W))`` in [0, 1].
Each face is ``(points (K, 3), color (3,))`` with K >= 3. Faces are drawn far to near.
A face with any point behind the camera is skipped.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.object3d.cameras import CameraBatch

Face = tuple[torch.Tensor, Sequence[float]]


def project_world(points: torch.Tensor, camera: CameraBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel centres and camera-space depth. ``points`` is (N, 3)."""
    if camera.model != "pinhole":
        raise ValueError("face rasterizer expects a pinhole camera")
    ones = torch.ones(points.shape[0], 1, dtype=points.dtype)
    world = torch.cat([points, ones], dim=1)
    cam = (camera.viewmats[0] @ world.T).T
    depth = cam[:, 2]
    uv = cam[:, :2] / depth.clamp(min=1e-4).unsqueeze(-1)
    k = camera.Ks[0]
    pixels = uv * k[:2, :2].diag() + k[:2, 2]
    return pixels, depth


def rasterize_faces(faces: Sequence[Face], camera: CameraBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """``rgb`` (3, H, W), ``alpha`` (H, W)."""
    painted: list[tuple[float, np.ndarray, tuple[int, int, int]]] = []
    for points, color in faces:
        pixels, depth = project_world(points, camera)
        if float(depth.min()) <= 1e-3:
            continue
        rgb = tuple(int(round(float(v) * 255)) for v in color)
        painted.append((float(depth.mean()), pixels.numpy(), rgb))
    painted.sort(key=lambda item: item[0], reverse=True)
    image = Image.new("RGBA", (camera.width, camera.height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for _depth, poly, rgb in painted:
        draw.polygon([tuple(p) for p in poly], fill=(*rgb, 255))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    rgb_t = torch.from_numpy(arr[..., :3]).permute(2, 0, 1).contiguous()
    alpha = torch.from_numpy(arr[..., 3]).contiguous()
    return rgb_t, alpha
