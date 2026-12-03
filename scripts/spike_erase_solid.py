"""Draw a figure, erase its body, then place the 3D solid whose shadow fills it.

Usage:
  python scripts/spike_erase_solid.py --exp configs/spikes/drawing_erase_bottle.yaml

The shadow is the solid's cast shadow. Marks (eye, beak, feet) are the lines
that stay after the body outline is erased. One crop window for all three pictures.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.object3d.cameras import orbit_cameras
from shadowgen.report.images import save_png
from shadowgen.scene.cast import cast_shadow_faces
from shadowgen.scene.chick import paint_chick
from shadowgen.scene.faces import rasterize_faces
from shadowgen.scene.marks import paint_tip_marks
from shadowgen.scene.picture import apply_window, content_window, outline, over
from shadowgen.scene.solid_mesh import apple_faces, bottle_faces, pear_faces
from shadowgen.scene.types import DirectionalLight


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def _row_span(mask: np.ndarray, row: int) -> tuple[int, int]:
    cols = np.where(mask[row])[0]
    return int(cols[0]), int(cols[-1])


def _paint(image: np.ndarray, mask: np.ndarray, marks: dict) -> np.ndarray:
    """Eye and beak sit on the shadow's neck. Feet leave the bottom of the shadow."""
    rows = np.where(mask.any(axis=1))[0]
    r0, r1 = int(rows[0]), int(rows[-1])
    height = max(1, r1 - r0)
    eye = marks["eye"]
    head_row = r0 + int(float(eye["y_frac"]) * height)
    head_row = min(max(head_row, r0), r1)
    # step down until the neck is wide enough to hold an eye
    half = max(4, int(float(eye["half_frac"]) * height))
    while head_row < r1 and (_row_span(mask, head_row)[1] - _row_span(mask, head_row)[0]) < half * 3:
        head_row += 1
    left, right = _row_span(mask, head_row)
    ex = (left + right) / 2 + float(eye.get("x_shift", 0.0)) * (right - left)
    canvas = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(canvas)
    ink = (18, 16, 14)
    draw.rectangle([ex - half, head_row - half, ex + half, head_row + half], fill=ink)
    beak = marks["beak"]
    bw = float(beak["w_frac"]) * height
    bh = float(beak["h_frac"]) * height
    draw.polygon([(right, head_row - bh), (right + bw, head_row), (right, head_row + bh)], fill=ink)
    foot = marks["feet"]
    drop = float(foot["drop_frac"]) * height
    base = _row_span(mask, r1)
    for frac in foot["x_fracs"]:
        fx = base[0] + float(frac) * (base[1] - base[0])
        draw.line([(fx, r1 - drop * 0.2), (fx, r1 + drop)], fill=ink, width=max(3, height // 70))
    return np.asarray(canvas)


def _to_u8(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _to_torch(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    torch.set_num_threads(int(ex.get("cpu_threads", 2)))
    light = DirectionalLight(float(ex["light"]["azimuth_deg"]), float(ex["light"]["elevation_deg"]))
    n_wall = int(ex["n_wall"])
    if "apple" in ex:
        obj = apple_faces(ex["apple"], light.azimuth_deg, light.elevation_deg, n_wall)
    elif "pear" in ex:
        obj = pear_faces(ex["pear"], light.azimuth_deg, light.elevation_deg, n_wall)
    else:
        obj = bottle_faces(ex["bottle"], light.azimuth_deg, light.elevation_deg, n_wall)
    shadow = cast_shadow_faces(obj, light, float(ex["shadow_gray"]), float(ex["shadow_lift"]))
    cam = ex["camera"]
    size = int(ex["size"])
    camera = orbit_cameras(
        torch.tensor([float(cam["azimuth_deg"])]),
        torch.tensor([float(cam["elevation_deg"])]),
        torch.tensor([float(cam["radius"])]),
        torch.tensor([float(cam["fov_deg"])]),
        [float(v) for v in cam["target"]],
        size,
    )
    shadow_rgb, shadow_a = rasterize_faces(shadow, camera)
    object_rgb, object_a = rasterize_faces(obj, camera)
    white = torch.ones(3, size, size)
    base = over(over(white, shadow_rgb, shadow_a), object_rgb, object_a)
    mask = (shadow_a > 0.4).numpy()
    obj_mask = (object_a > 0.4).numpy()
    if "apple" in ex:
        blank = np.full((size, size, 3), 255, np.uint8)
        spec = ex["chick"]
        composite = _to_torch(paint_chick(_to_u8(base), mask, obj_mask, spec, body_line=False))
        drawn = _to_torch(paint_chick(blank, mask, obj_mask, spec, body_line=True))
        erased = _to_torch(paint_chick(blank.copy(), mask, obj_mask, spec, body_line=False))
    else:
        drawn_lines = outline(shadow_a, int(ex["line_radius"]))
        if "pear" in ex:
            def marked(image: np.ndarray) -> np.ndarray:
                return paint_tip_marks(image, mask, obj_mask, ex["marks"])
        else:
            def marked(image: np.ndarray) -> np.ndarray:
                return _paint(image, mask, ex["marks"])
        composite = _to_torch(marked(_to_u8(base)))
        drawn = _to_torch(marked(_to_u8(drawn_lines)))
        erased = _to_torch(marked(_to_u8(white)))
    window = content_window(composite, float(ex["crop_margin"]))
    out = cfg.root / ex["output_dir"] / ex["run_name"]
    paths = {
        "drawn": out / "drawn.png",
        "erased": out / "erased.png",
        "composite": out / "composite.png",
        "lines": out / "lines.png",
    }
    save_png(apply_window(drawn, window), paths["drawn"])
    save_png(apply_window(erased, window), paths["erased"])
    save_png(apply_window(composite, window), paths["composite"])
    save_png(apply_window(erased, window), paths["lines"])
    print(f"{ex['run_name']} -> {paths['composite']}", flush=True)
    append_record(
        cfg.paths.manifest,
        RunRecord(
            stage=str(ex["stage"]),
            seed=cfg.seed,
            config=config_to_dict(cfg),
            outputs=[str(path) for path in paths.values()],
            metrics={
                "faces": len(obj),
                "shadow_px": int(mask.sum()),
                "object_px": int((object_a > 0.4).sum()),
            },
            notes=str(ex["notes"]),
        ),
    )


if __name__ == "__main__":
    main()
