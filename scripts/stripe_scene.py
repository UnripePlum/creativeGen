"""A real striped scene (bamboo forest, zebra, neon tubes ...) drawn by SDXL that hides one face.

  python -m shadowgen.gpu_guard -- python scripts/stripe_scene.py --exp configs/stripes/scene.yaml

No code-made bar layout. SDXL draws each scene from its prompt; at every step only what a left-right shake shows
(low x-frequency luminance, ``stripes.guided`` with motion "shake") is moved toward the face (an SDXL output
named in the config). Where the stripes sit, how wide they are and what they are made of is SDXL's choice, which
a rule cannot do. Writes <scene>/s<seed>.png, metrics.tsv and sheet.png (cols = picture | shake view | still
view | face), one manifest record per picture. People judge.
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
from shadowgen.stripes.encode import vertical_stripes
from shadowgen.stripes.faces import prepared_colour, prepared_face
from shadowgen.stripes.solve import views

LABEL_H, PAD = 20, 8


def corr(u: np.ndarray, v: np.ndarray) -> float:
    u, v = u.ravel() - u.mean(), v.ravel() - v.mean()
    return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def to_img(a: np.ndarray, view: int) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((view, view), Image.LANCZOS)


def even_stripes(n: int, count: int, frac: float) -> np.ndarray:
    """(1, n, n) plain vertical stripes, all the same width (``frac`` of the period). Carries no face."""
    flat = np.zeros((n, n))
    return vertical_stripes(flat, n // count, frac, frac, "left", "pixel").astype(np.float32)[None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    out = cfg.paths.outputs / ex["output_subdir"]
    n = int(cfg.models.sdxl.resolution)
    face_path = cfg.paths.outputs.parent / ex["face"]
    lo, hi = float(ex["target_range"][0]), float(ex["target_range"][1])
    if bool(ex.get("colour", False)):      # each colour channel held to the colour face (skin shows as colour)
        source = prepared_colour(face_path, n, ex["tone"])
        face = source.mean(0)
    else:
        face = prepared_face(face_path, n, ex["tone"], ex["align"])
        source = face[None]
    if bool(ex.get("grey_target", False)):   # hold only the brightness; colour is left to SDXL and the prompt
        source = source.mean(0, keepdims=True)

    hue = None                                   # coarse colour of the face, largest channel 1 (for sample.tint)
    if "hue_sigma" in ex:
        soft = np.stack([views(ch, 1, float(ex["hue_sigma"]))[2] for ch in prepared_colour(face_path, n, ex["tone"])])
        hue = torch.from_numpy((soft / (soft.max(0, keepdims=True) + 1e-6)).astype(np.float32))

    def target_for(st) -> np.ndarray:      # brightness range stripes on dark can reach; a scene may override it
        a, b = (float(v) for v in st.get("target_range", (lo, hi)))
        return (a + (b - a) * source).astype(np.float32)

    scenes = {name: dict(ex["sample"], **dict(over or {})) for name, over in ex["scenes"].items()}
    jobs = [(name, int(s)) for name in scenes for s in ex["seeds"] if not (out / name / f"s{int(s)}.png").exists()]
    if jobs:
        from shadowgen.drawing.sdxl import SDXLAdapter
        from shadowgen.models.registry import load_sdxl
        from shadowgen.stripes.guided import GuidedSpec, sample_guided

        sdxl = SDXLAdapter(load_sdxl(cfg), n)
        snapshot = config_to_dict(cfg)
        for name, seed in jobs:
            st = scenes[name]
            t0 = time.monotonic()
            stripes = st.get("stripes")        # optional: plain even stripes held early (sets the stripe grid)
            structure = None if not stripes else torch.from_numpy(
                even_stripes(n, int(stripes["count"]), float(stripes["frac"])))
            img = sample_guided(sdxl, str(st["prompt"]), str(ex["negative"]), torch.from_numpy(target_for(st)),
                                GuidedSpec.from_mapping(st), torch.Generator().manual_seed(seed), structure, hue)
            path = save_png(img.cpu(), out / name / f"s{seed}.png")
            dt = time.monotonic() - t0
            append_record(cfg.paths.manifest, RunRecord(ex["stage"], seed, {"run": snapshot, "scene": name},
                                                        [str(path)], {}, runtime_s=dt,
                                                        notes="striped scene hiding one face; people judge"))
            print(f"{name} s{seed}: {dt:.0f}s", flush=True)

    ev_len, ev_sig = int(ex["eval"]["length"]), float(ex["eval"]["sigma"])
    ref = views(face, 1, ev_sig)[2]
    rows = []
    for name in scenes:
        for s in ex["seeds"]:
            p = out / name / f"s{int(s)}.png"
            if p.exists():
                c = np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
                shake, _, still = views(c.mean(2), ev_len, ev_sig)
                rows.append((f"{name} s{int(s)}", c, shake, still, corr(shake, ref), corr(still, ref)))
    with open(out / "metrics.tsv", "w") as fh:
        fh.write("picture\tshake\tstill\thidden\n")
        for label, _, _, _, sh, st in sorted(rows, key=lambda r: -(r[4] - r[5])):
            fh.write(f"{label}\t{sh:.4f}\t{st:.4f}\t{sh - st:.4f}\n")
    v_px = int(ex["view_px"])
    sheet = Image.new("RGB", (PAD + 4 * (v_px + PAD), PAD + len(rows) * (LABEL_H + v_px + PAD)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, c, shake, still, sh, st) in enumerate(rows):
        y = PAD + i * (LABEL_H + v_px + PAD)
        d.text((PAD, y + 4), f"{label}  shake {sh:.2f} still {st:.2f}  |  shake  |  still  |  face", fill="black")
        for j, a in enumerate([c, shake, still, face]):
            sheet.paste(to_img(a, v_px).convert("RGB"), (PAD + j * (v_px + PAD), y + LABEL_H))
    sheet.save(out / "sheet.png")
    print(out / "sheet.png")


if __name__ == "__main__":
    main()
