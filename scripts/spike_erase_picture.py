"""Draw a picture, erase it, then insert the object whose shadow fills the hole.

Usage:
  python scripts/spike_erase_picture.py --exp configs/spikes/drawing_erase_rabbit.yaml

CPU only. The boxes and the light are the experiment file. The three pictures share
one crop so the pupil stays in the same place.
"""

from __future__ import annotations

import argparse

import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.object3d.cameras import orbit_cameras
from shadowgen.report.images import save_png
from shadowgen.scene.blocks import (
    Shade,
    block_faces,
    expand_rects,
    paper_square,
    shadow_faces,
    wall_square,
)
from shadowgen.scene.faces import rasterize_faces
from shadowgen.scene.picture import apply_window, content_window, outline, over
from shadowgen.scene.profile import profile_faces, shadow_polygons
from shadowgen.scene.types import DirectionalLight


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    torch.set_num_threads(int(ex.get("cpu_threads", 2)))

    light = DirectionalLight(float(ex["light"]["azimuth_deg"]), float(ex["light"]["elevation_deg"]))
    thick = float(ex["thick"])
    colors = {name: tuple(float(v) for v in rgb) for name, rgb in ex["colors"].items()}
    shade = Shade(float(ex["shade"]["floor"]), float(ex["shade"]["gain"]))
    pupil = colors["pupil"]
    if "parts" in ex:
        pieces = len(ex["parts"])
        obj = profile_faces(ex["parts"], thick, colors, light, shade)
        shadow = shadow_polygons(ex["parts"], thick, light, float(ex["shadow_gray"]), float(ex["shadow_lift"]))
    else:
        pieces = len(expand_rects(ex["rects"]))
        obj = block_faces(expand_rects(ex["rects"]), thick, colors, light, shade)
        shadow = shadow_faces(expand_rects(ex["rects"]), thick, light, float(ex["shadow_gray"]), float(ex["shadow_lift"]))
    mark = ex["object_pupil"]
    obj.append(wall_square(
        float(mark["x"]), float(mark["z"]), float(mark["half_x"]), float(mark["half_z"]), float(mark["y"]), pupil,
    ))
    dot = ex["shadow_pupil"]
    eye = paper_square(
        (float(dot["x"]), thick * 0.5, float(dot["z"])),
        float(dot["half"]),
        light,
        pupil,
        float(ex["pupil_lift"]),
    )

    cam_spec = ex["camera"]
    size = int(ex["size"])
    camera = orbit_cameras(
        torch.tensor([float(cam_spec["azimuth_deg"])]),
        torch.tensor([float(cam_spec["elevation_deg"])]),
        torch.tensor([float(cam_spec["radius"])]),
        torch.tensor([float(cam_spec["fov_deg"])]),
        [float(v) for v in cam_spec["target"]],
        size,
    )
    shadow_rgb, shadow_a = rasterize_faces(shadow, camera)
    eye_rgb, eye_a = rasterize_faces([eye], camera)
    object_rgb, object_a = rasterize_faces(obj, camera)
    white = torch.ones(3, size, size)
    composite = over(over(over(white, shadow_rgb, shadow_a), eye_rgb, eye_a), object_rgb, object_a)
    drawn = over(outline(shadow_a, int(ex["line_radius"])), eye_rgb, eye_a)
    erased = over(white, eye_rgb, eye_a)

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
    print(f"pieces {pieces} -> {paths['composite']}", flush=True)
    append_record(
        cfg.paths.manifest,
        RunRecord(
            stage=str(ex["stage"]),
            seed=cfg.seed,
            config=config_to_dict(cfg),
            outputs=[str(path) for path in paths.values()],
            metrics={
                "pieces": pieces,
                "shadow_px": int((shadow_a > 0.4).sum()),
                "object_px": int((object_a > 0.4).sum()),
                "ink_px": int((eye_a > 0.4).sum()),
            },
            notes=str(ex.get("notes", "erase picture")),
        ),
    )


if __name__ == "__main__":
    main()
