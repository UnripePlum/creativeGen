"""One hidden face in thick white vertical bars on black (the user's reference style), drawn by SDXL.

  python -m shadowgen.gpu_guard -- python scripts/stripe_bars.py --exp configs/stripes/bars.yaml

Steps: face (SDXL output named in the config) -> bar layout by code (``stripes.bars``: bar width per row follows
the face's brightness; with ``colour: true`` each RGB channel of a colour face sets its own width) -> SDXL samples the picture, first held to
the whole layout, then only to what a left-right shake shows (``stripes.guided``). Each setting overrides
``layout``, ``sample`` and ``tone``. Writes <setting>/layout.png, <setting>/s<seed>.png, metrics.tsv and sheet.png
(cols = picture | shake view | still view | face), one manifest record per picture. People judge.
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
from shadowgen.stripes.bars import BarLayoutSpec, bar_layout, colour_bar_layout
from shadowgen.stripes.faces import prepared_colour, prepared_face
from shadowgen.stripes.solve import views

LABEL_H, PAD = 20, 8


def corr(u: np.ndarray, v: np.ndarray) -> float:
    u, v = u.ravel() - u.mean(), v.ravel() - v.mean()
    return float((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def bar_score(pic: np.ndarray, face: np.ndarray, length: int, sigma: float, small_sigma: float) -> dict[str, float]:
    """shake = how much the shake view looks like the face; still = how much the eye-blurred still does (the
    picture seen large); small = the same for the picture seen shrunk (blur ``small_sigma``);
    hidden = shake - still; gap = small - still (high: seen small, not seen large)."""
    shake, _, still = views(pic, length, sigma)
    ref = views(face, 1, sigma)[2]
    r = {"shake": corr(shake, ref), "still": corr(still, ref),
         "small": corr(views(pic, 1, small_sigma)[2], views(face, 1, small_sigma)[2])}
    r["hidden"] = r["shake"] - r["still"]
    r["gap"] = r["small"] - r["still"]
    return r


def rgb(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def to_img(a: np.ndarray, view: int) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((view, view), Image.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    out = cfg.paths.outputs / ex["output_subdir"]
    n = int(cfg.models.sdxl.resolution)
    face_path = cfg.paths.outputs.parent / ex["face"]
    colour = bool(ex.get("colour", False))       # colour: each RGB channel of the face sets its own bar width
    def source_for(tone):
        return prepared_colour(face_path, n, tone) if colour else prepared_face(face_path, n, tone, ex["align"])

    face = source_for(dict(ex["tone"], saturation=1.0))
    face = face.mean(0) if colour else face
    make_layout = colour_bar_layout if colour else bar_layout

    settings = {}
    for name, over in ex["settings"].items():
        over = dict(over or {})
        lay = BarLayoutSpec.from_mapping(dict(ex["layout"], **dict(over.get("layout", {}))))
        source = source_for(dict(ex["tone"], **dict(over.get("tone", {}))))
        settings[name] = (make_layout(source, lay), dict(ex["sample"], **dict(over.get("sample", {}))))
        (out / name).mkdir(parents=True, exist_ok=True)
        to_img(settings[name][0].transpose(1, 2, 0), n).save(out / name / "layout.png")

    jobs = [(name, int(s)) for name in settings for s in ex["seeds"] if not (out / name / f"s{int(s)}.png").exists()]
    if jobs:
        from shadowgen.drawing.sdxl import SDXLAdapter
        from shadowgen.models.registry import load_sdxl
        from shadowgen.stripes.guided import GuidedSpec, sample_guided

        sdxl = SDXLAdapter(load_sdxl(cfg), n)
        snapshot = config_to_dict(cfg)
        for name, seed in jobs:
            layout, st = settings[name]
            t0 = time.monotonic()
            img = sample_guided(sdxl, str(st["prompt"]), str(st["negative"]), torch.from_numpy(layout),
                                GuidedSpec.from_mapping(st), torch.Generator().manual_seed(seed))
            path = save_png(img.cpu(), out / name / f"s{seed}.png")
            dt = time.monotonic() - t0
            append_record(cfg.paths.manifest, RunRecord(ex["stage"], seed, {"run": snapshot, "setting": name},
                                                        [str(path)], {}, runtime_s=dt,
                                                        notes="stripe bars, one face; people judge"))
            print(f"{name} s{seed}: {dt:.0f}s", flush=True)

    ev_len, ev_sig = int(ex["eval"]["length"]), float(ex["eval"]["sigma"])
    rows = []
    for name, (layout, _) in settings.items():
        rows.append((f"{name} layout", layout.transpose(1, 2, 0).astype(np.float64)))
        rows += [(f"{name} s{int(s)}", rgb(out / name / f"s{int(s)}.png")) for s in ex["seeds"]
                 if (out / name / f"s{int(s)}.png").exists()]
    ev_small = float(ex["eval"].get("small_sigma", ev_len / 2))
    scored = [(label, c, bar_score(c.mean(2), face, ev_len, ev_sig, ev_small)) for label, c in rows]
    with open(out / "metrics.tsv", "w") as fh:
        fh.write("picture\tshake\tstill\thidden\tsmall\tgap\n")
        for label, _, m in sorted(scored, key=lambda r: -r[2]["gap"]):
            fh.write(f"{label}\t{m['shake']:.4f}\t{m['still']:.4f}\t{m['hidden']:.4f}\t{m['small']:.4f}\t{m['gap']:.4f}\n")
    v_px = int(ex["view_px"])
    sheet = Image.new("RGB", (PAD + 4 * (v_px + PAD), PAD + len(scored) * (LABEL_H + v_px + PAD)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (label, c, m) in enumerate(scored):
        y = PAD + i * (LABEL_H + v_px + PAD)
        d.text((PAD, y + 4), f"{label}  shake {m['shake']:.2f} still {m['still']:.2f}  |  shake  |  still  |  face",
               fill="black")
        shake, _, still = views(c.mean(2), ev_len, ev_sig)
        for j, a in enumerate([c, shake, still, face]):
            sheet.paste(to_img(a, v_px).convert("RGB"), (PAD + j * (v_px + PAD), y + LABEL_H))
    sheet.save(out / "sheet.png")
    print(out / "sheet.png")


if __name__ == "__main__":
    main()
