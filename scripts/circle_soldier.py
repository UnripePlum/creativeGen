"""Circle sketch -> a soldier at each circle. Generates every scene x layout x seed that is missing.

  python -m shadowgen.gpu_guard -- python scripts/circle_soldier.py --exp configs/soldier/circle_soldier.yaml

Writes <outputs>/<output_subdir>/<scene>/<layout>/s<seed>.png, the same picture with the circles
outlined (``*_circles.png``, review only), a review sheet ``sheet.png`` per scene, and one manifest
record per new picture. People judge the results.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png
from shadowgen.soldier.circles import Circle, circle_mask, circles_from_config, circles_from_png, draw_circles

LABEL_H, PAD = 20, 8


def layout_circles(spec, root: Path) -> list[Circle]:
    if "png" in spec:
        return circles_from_png(root / str(spec["png"]))
    return circles_from_config(spec.get("circles", []))


def outlined(path: Path, circles: list[Circle]) -> Image.Image:
    im = Image.open(path).convert("RGB")
    ring = draw_circles(circles, im.width, outline=True)
    red = Image.new("RGB", im.size, (255, 40, 40))
    return Image.composite(red, im, ring)


def sheet(rows: list[tuple[str, list[Image.Image]]], view: int) -> Image.Image:
    cols = max(len(ims) for _, ims in rows)
    out = Image.new("RGB", (PAD + cols * (view + PAD), PAD + len(rows) * (LABEL_H + view + PAD)), "white")
    d = ImageDraw.Draw(out)
    for i, (label, ims) in enumerate(rows):
        y = PAD + i * (LABEL_H + view + PAD)
        d.text((PAD, y + 4), label, fill="black")
        for j, im in enumerate(ims):
            out.paste(im.resize((view, view), Image.LANCZOS), (PAD + j * (view + PAD), y + LABEL_H))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    root = Path(__file__).resolve().parent.parent
    out_root = cfg.paths.outputs / ex["output_subdir"]
    res = int(cfg.models.sdxl.resolution)
    layouts = {name: layout_circles(spec, root) for name, spec in ex["layouts"].items()}
    jobs = [(sc, lay, int(seed)) for sc in ex["scenes"] for lay in layouts for seed in ex["seeds"]
            if not (out_root / sc / lay / f"s{int(seed)}.png").exists()]

    if jobs:
        from shadowgen.drawing.sdxl import SDXLAdapter
        from shadowgen.models.registry import load_sdxl
        from shadowgen.soldier.sampler import Region, RegionSampleSpec, ScenePrompts, sample_regions

        sdxl = SDXLAdapter(load_sdxl(cfg), res)
        spec = RegionSampleSpec.from_mapping(ex["sample"])
        snapshot = config_to_dict(cfg)
        p = ex["prompts"]
        for sc, lay, seed in jobs:
            bg = str(ex["scenes"][sc]["prompt"])
            circles = layouts[lay]
            if circles:
                scene = ScenePrompts(bg, str(p["joint"]).format(scene=bg), str(p["negative_scene"]))
            else:                                   # appearance check: the soldier prompt alone
                scene = ScenePrompts(str(p["soldier"]), str(p["soldier"]), str(p["negative_soldier"]))
            regions = [Region(circle_mask([c], res, float(ex["feather_frac"])),
                              str(p["soldier_far"] if c.r < float(ex["far_below_r"]) else p["soldier"]),
                              str(p["negative_soldier"])) for c in circles]
            t0 = time.monotonic()
            path = out_root / sc / lay / f"s{seed}.png"
            if ex.get("method", "regions") == "collage" and circles:
                from shadowgen.soldier.collage import collage_sample
                col = ex["collage"]
                img, layout = collage_sample(
                    sdxl, circles, scene, str(p["sprite"]), str(p["negative_soldier"]),
                    str(p["joint"]).format(scene=bg), str(p["negative_refine"]), spec, float(col["refine_strength"]),
                    float(col["key_threshold"]), int(col["key_feather_px"]), seed)
                save_png(layout.cpu(), path.with_name(f"s{seed}_layout.png"))
            else:
                img = sample_regions(sdxl, regions, scene, spec, torch.Generator().manual_seed(seed))
            save_png(img.cpu(), path)
            dt = time.monotonic() - t0
            append_record(cfg.paths.manifest, RunRecord(
                ex["stage"], seed, {"run": snapshot, "scene": sc, "layout": lay,
                                    "circles": [c.__dict__ for c in layouts[lay]]},
                [str(path)], {}, runtime_s=dt, notes="circle soldier; people judge"))
            print(f"{sc}/{lay} s{seed}: {dt:.0f}s", flush=True)

    view = int(ex["report"]["view_px"])
    for sc in ex["scenes"]:
        rows = []
        for lay, circles in layouts.items():
            paths = [out_root / sc / lay / f"s{int(s)}.png" for s in ex["seeds"]]
            ims = [outlined(q, circles) for q in paths if q.exists()]
            for q, im in zip(paths, ims):
                im.save(q.with_name(q.stem + "_circles.png"))
            rows.append((f"{sc} / {lay} ({len(circles)} circles)", ims))
        sheet(rows, view).save(out_root / sc / "sheet.png")
        print(f"sheet: {out_root / sc / 'sheet.png'}")


if __name__ == "__main__":
    main()
