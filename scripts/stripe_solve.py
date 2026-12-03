"""Solve the stripe picture in closed form (Fourier least squares) instead of hand-made stripe widths, for every
motion-blur length x eye-blur sigma x still weight in the config; compare with a baseline picture.

  python scripts/stripe_solve.py --exp configs/stripes/solve.yaml

Writes metrics.tsv (best first), for the top_k settings the grey picture and its line-screen version, and
sheet.png (rows = baseline + top settings; cols = picture | shake view | nod view | still view | A | B).
CPU only; faces are SDXL outputs named in the config.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from shadowgen.stripes.encode import align, tone
from shadowgen.stripes.solve import line_screen, score, solve, views

LABEL_H, PAD = 20, 8


def load_gray(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0


def to_img(a: np.ndarray, view: int) -> Image.Image:
    lo, hi = float(a.min()), float(a.max())
    a = (a - lo) / max(hi - lo, 1e-9) if (lo < 0 or hi > 1) else a
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((view, view), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True)
    cfg = OmegaConf.to_container(OmegaConf.load(ap.parse_args().exp), resolve=True)["experiment"]
    root = Path(__file__).resolve().parent.parent
    out = root / "outputs" / cfg["output_subdir"]
    out.mkdir(parents=True, exist_ok=True)
    n, t, al = int(cfg["size"]), cfg["tone"], cfg["align"]

    def face(key):
        g = align(load_gray(root / cfg[key], n), n, al["top_frac"], al["width_frac"], al["backdrop"])
        return tone(g, t["lo_pct"], t["hi_pct"], t["gamma"])

    a, b = face("face_a"), face("face_b")
    ev_len, ev_sigma = int(cfg["eval"]["length"]), float(cfg["eval"]["sigma"])
    screen = int(cfg["screen_px"])
    results = []
    for length, sigma, sw in itertools.product(cfg["lengths"], cfg["sigmas"], cfg["still_weights"]):
        grey = solve(a, b, int(length), float(sigma), float(sw), float(cfg["still_target"]))
        lines = line_screen(grey, screen)
        setting = {"length": int(length), "sigma": float(sigma), "still_weight": float(sw)}
        results.append((setting, score(lines, a, b, ev_len, ev_sigma), grey, lines))
    results.sort(key=lambda r: -r[1]["sep"])
    with open(out / "metrics.tsv", "w") as fh:
        keys = list(results[0][0]) + list(results[0][1])
        fh.write("\t".join(keys) + "\n")
        for setting, m, *_ in results:
            fh.write("\t".join(str(round(v, 4) if isinstance(v, float) else v)
                                for v in [*setting.values(), *m.values()]) + "\n")

    v_px = int(cfg["view_px"])
    rows = []
    if cfg.get("baseline"):
        base = load_gray(root / cfg["baseline"], n)
        m = score(base, a, b, ev_len, ev_sigma)
        rows.append((f"baseline (encode r4)  sep {m['sep']:.3f}", base))
    for setting, m, grey, lines in results[: int(cfg["top_k"])]:
        name = "L{length}_s{sigma}_w{still_weight}".format(**setting)
        to_img(grey, n).save(out / f"{name}_grey.png")
        to_img(lines, n).save(out / f"{name}_lines.png")
        rows.append((f"{name} lines  sep {m['sep']:.3f}", lines))
    sheet = Image.new("RGB", (PAD + 6 * (v_px + PAD), PAD + len(rows) * (LABEL_H + v_px + PAD)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, pic) in enumerate(rows):
        y = PAD + i * (LABEL_H + v_px + PAD)
        d.text((PAD, y + 4), label + "  |  shake  |  nod  |  still (eye blur)  |  A  |  B", fill="black")
        for j, c in enumerate([pic, *views(pic, ev_len, ev_sigma), a, b]):
            sheet.paste(to_img(c, v_px), (PAD + j * (v_px + PAD), y + LABEL_H))
    sheet.save(out / "sheet.png")
    print(out / "sheet.png")


if __name__ == "__main__":
    main()
