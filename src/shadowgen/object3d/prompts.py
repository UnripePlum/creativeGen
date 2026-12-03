"""View-dependent prompts (DreamFusion-style suffixes) and the bridge source prompt.

Contract
--------
``view_labels(azimuth_deg, elevation_deg, spec) -> list[str]`` maps camera angles to one of
the labels in ``spec["suffixes"]``: "overhead" above ``overhead_min_elevation_deg``, else
"front" within ``front_half_angle_deg`` of azimuth 0, "back" within ``back_half_angle_deg``
of 180, otherwise "side".
``prompt_table(object_spec, views_spec) -> PromptTable`` gives, per label, the target prompt
(full prompt + suffix) and the bridge source prompt (subject + suffix + source descriptors).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class PromptTable:
    labels: tuple[str, ...]
    target: Mapping[str, str]
    source: Mapping[str, str]
    uncond: str


def view_labels(azimuth_deg: torch.Tensor, elevation_deg: torch.Tensor, spec: Mapping[str, Any]) -> list[str]:
    labels = []
    for az, el in zip(azimuth_deg.tolist(), elevation_deg.tolist()):
        dist_front = abs((az + 180.0) % 360.0 - 180.0)  # angular distance to azimuth 0
        if el >= float(spec["overhead_min_elevation_deg"]):
            labels.append("overhead")
        elif dist_front <= float(spec["front_half_angle_deg"]):
            labels.append("front")
        elif dist_front >= 180.0 - float(spec["back_half_angle_deg"]):
            labels.append("back")
        else:
            labels.append("side")
    return labels


def prompt_table(object_spec: Mapping[str, Any], views_spec: Mapping[str, Any]) -> PromptTable:
    suffixes = views_spec["suffixes"]
    return PromptTable(
        labels=tuple(suffixes),
        target={k: object_spec["prompt"] + s for k, s in suffixes.items()},
        source={k: object_spec["subject"] + s + object_spec["source_descriptors"] for k, s in suffixes.items()},
        uncond=object_spec["negative_prompt"],
    )
