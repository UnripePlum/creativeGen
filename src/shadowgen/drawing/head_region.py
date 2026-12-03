"""A free disk at the far tip of the cast shadow, where a face can be drawn.

Contract
--------
``shadow_tip_disk(zones, radius_frac) -> (1, H, W)`` in {0, 1}.
The tip is the shadow pixel farthest from the object's centroid (or from the image centre
when the object is empty). The disk radius is ``radius_frac * sqrt(shadow area)`` in pixels.
``radius_frac`` must be positive. The disk may cross the shadow edge, so a beak or a leg can
leave the gray shape. An empty shadow returns an empty mask.
"""
from __future__ import annotations

import torch

from shadowgen.drawing.zones import Zones


def shadow_tip_disk(zones: Zones, radius_frac: float) -> torch.Tensor:
    if radius_frac <= 0:
        raise ValueError(f"radius_frac must be positive, got {radius_frac}")
    shadow = zones.shadow[0] > 0.5
    if not bool(shadow.any()):
        return torch.zeros_like(zones.shadow)
    ys, xs = torch.where(shadow)
    obj = zones.obj[0] > 0.5
    if bool(obj.any()):
        oy, ox = torch.where(obj)
        cy, cx = oy.float().mean(), ox.float().mean()
    else:
        cy = torch.tensor(shadow.shape[0] / 2, device=shadow.device)
        cx = torch.tensor(shadow.shape[1] / 2, device=shadow.device)
    dist = (ys.float() - cy) ** 2 + (xs.float() - cx) ** 2
    tip = int(dist.argmax())
    ty, tx = ys[tip].float(), xs[tip].float()
    radius = radius_frac * torch.sqrt(shadow.sum().float())
    yy = torch.arange(shadow.shape[0], device=shadow.device).view(-1, 1)
    xx = torch.arange(shadow.shape[1], device=shadow.device).view(1, -1)
    disk = (yy - ty) ** 2 + (xx - tx) ** 2 <= radius ** 2
    return disk.float()[None]
