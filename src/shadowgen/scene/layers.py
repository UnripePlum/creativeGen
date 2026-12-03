"""Scene-layer file contract: one perspective top-down view of an object standing on the paper.

Files in a layers directory
---------------------------
``layers.json``: ``{"schema": 1, "image_px": H, "window": {"center_xy": [x, y], "extent": E},
                   "camera_height": h, "light": {"azimuth_deg": a, "elevation_deg": e},
                   "source": {"kind": "gaussians", "name": str, ...}}``
``layers.npz``:  ``object_rgba`` uint8 [H, W, 4]  the object in image space; RGB premultiplied by
                                                  alpha (composite as rgb + (1 - alpha) * below);
                 ``shadow``      uint8 [H, W]     cast-shadow coverage x 255 on the paper, including
                                                  the part under the object.

Convention
----------
The image shows the square paper window of side ``extent`` centred at ``center_xy`` (world units,
z = 0 is the paper). A pinhole camera sits at height ``camera_height`` above the window centre,
looking straight down, with focal length chosen so the window exactly fills the image. Every
point of the paper plane therefore lands where the shared paper raster puts it
(``scene.types``: row 0 at +y, column 0 at -x), whatever the height, so ``shadow`` (and any
drawing) stays in paper space, while the object, which stands above the paper, is seen in
perspective (its side shows when it is off-centre; smaller height = stronger perspective).
Compose bottom to top: paper, drawing, shadow, object.

API
---
``SceneLayers`` (frozen); ``save_layers(directory, layers)`` writes the npz then the json, each
atomically (temp file + ``os.replace``; json last marks completion); ``load_layers(directory)``
validates schema, shapes and dtypes and raises ``ValueError``.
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
JSON_NAME = "layers.json"
NPZ_NAME = "layers.npz"


@dataclass(frozen=True)
class SceneLayers:
    image_px: int
    window_center_xy: tuple[float, float]
    window_extent: float
    camera_height: float
    light_azimuth_deg: float
    light_elevation_deg: float
    source: Mapping[str, Any]          # {"kind": ..., "name": ..., ...}
    object_rgba: np.ndarray            # uint8 [H, W, 4], premultiplied
    shadow: np.ndarray                 # uint8 [H, W]


def validate(layers: SceneLayers) -> None:
    h = layers.image_px
    expect = {"object_rgba": (h, h, 4), "shadow": (h, h)}
    for name, shape in expect.items():
        a = getattr(layers, name)
        if not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != shape:
            got = (getattr(a, "dtype", None), getattr(a, "shape", None))
            raise ValueError(f"{name}: expected uint8 {shape}, got {got}")
    if not (layers.window_extent > 0 and layers.camera_height > 0):
        raise ValueError("window_extent and camera_height must be > 0")
    if not isinstance(layers.source.get("name"), str):
        raise ValueError(f"source must have a name, got {dict(layers.source)}")
    rgba = layers.object_rgba.astype(np.int16)
    if (rgba[..., :3] > rgba[..., 3:]).any():
        raise ValueError("object_rgba must be premultiplied (rgb <= alpha)")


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


def save_layers(directory: Path, layers: SceneLayers) -> Path:
    validate(layers)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(directory / NPZ_NAME, lambda fh: np.savez_compressed(
        fh, object_rgba=layers.object_rgba, shadow=layers.shadow))
    meta = {
        "schema": SCHEMA, "image_px": layers.image_px,
        "window": {"center_xy": list(layers.window_center_xy), "extent": layers.window_extent},
        "camera_height": layers.camera_height,
        "light": {"azimuth_deg": layers.light_azimuth_deg, "elevation_deg": layers.light_elevation_deg},
        "source": dict(layers.source),
    }
    _atomic_write(directory / JSON_NAME, lambda fh: fh.write(json.dumps(meta, indent=2).encode()))
    return directory


def load_layers(directory: Path) -> SceneLayers:
    directory = Path(directory)
    meta = json.loads((directory / JSON_NAME).read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{directory}: schema {meta.get('schema')!r}, expected {SCHEMA}")
    with np.load(directory / NPZ_NAME) as z:
        arrays = {k: z[k] for k in ("object_rgba", "shadow")}
    layers = SceneLayers(
        image_px=int(meta["image_px"]),
        window_center_xy=tuple(float(v) for v in meta["window"]["center_xy"]),
        window_extent=float(meta["window"]["extent"]),
        camera_height=float(meta["camera_height"]),
        light_azimuth_deg=float(meta["light"]["azimuth_deg"]),
        light_elevation_deg=float(meta["light"]["elevation_deg"]),
        source=dict(meta["source"]),
        **arrays,
    )
    validate(layers)
    return layers
