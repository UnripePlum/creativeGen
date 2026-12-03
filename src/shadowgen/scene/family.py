"""Shadow-family file contract: one object's cast shadows over a grid of (elevation, yaw).

Files in a family directory
---------------------------
``family.json``: ``{"schema": 1, "canvas_px": H, "px_per_world": s,
                   "source": {"kind": "primitive" | "gaussians", "name": str, ...},
                   "entries": [{"index": i, "elevation_deg": e, "yaw_deg": y}, ...]}``
``family.npz``:  ``shadow``     uint8 [N, H, W]    cast-shadow coverage x 255, including the part
                                                   under the object;
                 ``footprint``  uint8 [N, H, W]    top-down object alpha x 255;
                 ``object_rgb`` uint8 [N, H, W, 3] top-down colour premultiplied by the footprint
                                                   (zeros when the source has no colour).
Entry ``i`` is row ``i`` of every array (``entries[i]["index"] == i``).

Convention
----------
Top-down paper view, H = W = canvas_px. The object's ground-contact centre is the canvas centre;
world +x is image right, world +y is image up; ``px_per_world`` pixels per world unit. Canonical
light: the shadow falls towards +x (image right). ``yaw_deg`` is the object's rotation about the
vertical axis, counter-clockwise seen from above. Absolute light azimuth is not an axis (in a
top-down view it only rotates the picture), so a family spans elevation x yaw.

API
---
``FamilyEntry``, ``ShadowFamily`` (frozen); ``save_family(directory, family)`` writes both files
atomically (each via a temp file + ``os.replace``; ``family.json`` last, so it marks completion);
``load_family(directory)`` validates schema, shapes and dtypes and raises ``ValueError``.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SCHEMA = 1
JSON_NAME = "family.json"
NPZ_NAME = "family.npz"
SOURCE_KINDS = ("primitive", "gaussians")


@dataclass(frozen=True)
class FamilyEntry:
    index: int
    elevation_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class ShadowFamily:
    canvas_px: int
    px_per_world: float
    source: Mapping[str, Any]          # {"kind": ..., "name": ..., ...}
    entries: tuple[FamilyEntry, ...]
    shadow: np.ndarray                 # uint8 [N, H, W]
    footprint: np.ndarray              # uint8 [N, H, W]
    object_rgb: np.ndarray             # uint8 [N, H, W, 3]


def validate(f: ShadowFamily) -> None:
    n, h = len(f.entries), f.canvas_px
    if f.source.get("kind") not in SOURCE_KINDS or not isinstance(f.source.get("name"), str):
        raise ValueError(f"source must have kind in {SOURCE_KINDS} and a name, got {dict(f.source)}")
    expect = {"shadow": (n, h, h), "footprint": (n, h, h), "object_rgb": (n, h, h, 3)}
    for name, shape in expect.items():
        a = getattr(f, name)
        if not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != shape:
            got = (getattr(a, "dtype", None), getattr(a, "shape", None))
            raise ValueError(f"{name}: expected uint8 {shape}, got {got}")
    for i, e in enumerate(f.entries):
        if e.index != i:
            raise ValueError(f"entries[{i}].index == {e.index}, expected {i}")
    if not f.px_per_world > 0:
        raise ValueError("px_per_world must be > 0")


def _atomic_write(path: Path, write) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            write(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def save_family(directory: Path, family: ShadowFamily) -> Path:
    validate(family)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(directory / NPZ_NAME, lambda fh: np.savez_compressed(
        fh, shadow=family.shadow, footprint=family.footprint, object_rgb=family.object_rgb))
    meta = {
        "schema": SCHEMA, "canvas_px": family.canvas_px, "px_per_world": family.px_per_world,
        "source": dict(family.source),
        "entries": [{"index": e.index, "elevation_deg": e.elevation_deg, "yaw_deg": e.yaw_deg}
                    for e in family.entries],
    }
    _atomic_write(directory / JSON_NAME, lambda fh: fh.write(json.dumps(meta, indent=2).encode()))
    return directory


def load_family(directory: Path) -> ShadowFamily:
    directory = Path(directory)
    meta = json.loads((directory / JSON_NAME).read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{directory}: schema {meta.get('schema')!r}, expected {SCHEMA}")
    with np.load(directory / NPZ_NAME) as z:
        arrays = {k: z[k] for k in ("shadow", "footprint", "object_rgb")}
    family = ShadowFamily(
        canvas_px=int(meta["canvas_px"]), px_per_world=float(meta["px_per_world"]),
        source=dict(meta["source"]),
        entries=tuple(FamilyEntry(int(e["index"]), float(e["elevation_deg"]), float(e["yaw_deg"]))
                      for e in meta["entries"]),
        **arrays,
    )
    validate(family)
    return family
