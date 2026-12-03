"""SDXL draws the stripe picture held to the solved two-face layout, for every seed x setting.

  python -m shadowgen.gpu_guard -- python scripts/stripe_guided.py --exp configs/stripes/guided.yaml

Steps: faces (SDXL outputs in the config) -> solved layout (``stripes.solve``, CPU) -> guided SDXL sampling.
Writes target.png, <setting>/s<seed>.png, metrics.tsv (separation of every picture, best first) and sheet.png
(rows = target + pictures; cols = picture | shake | nod | still | A | B), one manifest record per picture.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png
from shadowgen.stripes.faces import prepared_face
from shadowgen.stripes.solve import score, solve, views

LABEL_H, PAD = 20, 8


def gray(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0


def to_img(a: np.ndarray, view: int) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((view, view), Image.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    root = cfg.paths.outputs.parent
    out = cfg.paths.outputs / ex["output_subdir"]
    n = int(cfg.models.sdxl.resolution)
    a = prepared_face(root / ex["face_a"], n, ex["tone"], ex["align"])
    b = prepared_face(root / ex["face_b"], n, ex["tone"], ex["align"])
    sv = ex["solve"]
    target = solve(a, b, int(sv["length"]), float(sv["sigma"]), float(sv["still_weight"]), float(sv["still_target"]))
    out.mkdir(parents=True, exist_ok=True)
    to_img(target, n).save(out / "target.png")

    settings = {name: dict(ex["sample"], **dict(over or {})) for name, over in ex["settings"].items()}
    jobs = [(name, int(s)) for name in settings for s in ex["seeds"] if not (out / name / f"s{int(s)}.png").exists()]
    if jobs:
        from shadowgen.drawing.sdxl import SDXLAdapter
        from shadowgen.models.registry import load_sdxl
        from shadowgen.stripes.guided import GuidedSpec, sample_guided

        sdxl = SDXLAdapter(load_sdxl(cfg), n)
        snapshot = config_to_dict(cfg)
        tgt = torch.from_numpy(target.astype(np.float32))[None]
        for name, seed in jobs:
            st = settings[name]
            t0 = time.monotonic()
            img = sample_guided(sdxl, str(st["prompt"]), str(ex["negative"]), tgt, GuidedSpec.from_mapping(st),
                                torch.Generator().manual_seed(seed))
            path = save_png(img.cpu(), out / name / f"s{seed}.png")
            dt = time.monotonic() - t0
            append_record(cfg.paths.manifest, RunRecord(ex["stage"], seed, {"run": snapshot, "setting": name},
                                                        [str(path)], {}, runtime_s=dt,
                                                        notes="stripe guided diffusion; people judge"))
            print(f"{name} s{seed}: {dt:.0f}s", flush=True)

    ev_len, ev_sig = int(ex["eval"]["length"]), float(ex["eval"]["sigma"])
    rows = [("target (solved, code)", target, score(target, a, b, ev_len, ev_sig))]
    for name in settings:
        for s in ex["seeds"]:
            p = out / name / f"s{int(s)}.png"
            if p.exists():
                g = gray(p)
                rows.append((f"{name} s{int(s)}", g, score(g, a, b, ev_len, ev_sig)))
    with open(out / "metrics.tsv", "w") as fh:
        keys = list(rows[0][2])
        fh.write("\t".join(["picture", *keys]) + "\n")
        for label, _, m in sorted(rows, key=lambda r: -r[2]["sep"]):
            fh.write("\t".join([label, *(f"{m[k]:.4f}" for k in keys)]) + "\n")
    v_px = int(ex["view_px"])
    sheet = Image.new("RGB", (PAD + 6 * (v_px + PAD), PAD + len(rows) * (LABEL_H + v_px + PAD)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, g, m) in enumerate(rows):
        y = PAD + i * (LABEL_H + v_px + PAD)
        d.text((PAD, y + 4), f"{label}  sep {m['sep']:.3f}  |  shake  |  nod  |  still  |  A  |  B", fill="black")
        for j, c in enumerate([g, *views(g, ev_len, ev_sig), a, b]):
            sheet.paste(to_img(c, v_px), (PAD + j * (v_px + PAD), y + LABEL_H))
    sheet.save(out / "sheet.png")
    print(out / "sheet.png")


if __name__ == "__main__":
    main()
