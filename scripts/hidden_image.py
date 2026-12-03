"""Hidden-image illusion: one SDXL picture per (prompt, pattern, guide, seed), plus a review sheet.

Writes <output_subdir>/<prompt>/<pattern>/<guide>_s<seed>.png, pattern_<name>.png, sheet.png (each
picture shown at full view size next to a thumbnail, which is how the hidden pattern pops out) and
one manifest record per picture. Every picture is kept; choosing is for people.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.hidden.guide import GuideSpec, make_pattern
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png, to_pil


def sheet(rows: list[tuple[str, Path, list[tuple[str, Path]]]], view_px: int, thumb_px: int) -> Image.Image:
    label_h, pad = 22, 8
    n = max(len(c) for _, _, c in rows)
    cell = view_px + thumb_px + pad
    w = pad + thumb_px + pad + n * (cell + pad)
    h = pad + len(rows) * (label_h + view_px + pad)
    out = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(out)
    for r, (label, pattern, cells) in enumerate(rows):
        y = pad + r * (label_h + view_px + pad)
        d.text((pad, y + 4), label, fill="black")
        out.paste(Image.open(pattern).convert("RGB").resize((thumb_px, thumb_px)), (pad, y + label_h))
        for c, (name, path) in enumerate(cells):
            x = pad + thumb_px + pad + c * (cell + pad)
            im = Image.open(path).convert("RGB")
            d.text((x, y + 4), name, fill="black")
            out.paste(im.resize((view_px, view_px), Image.LANCZOS), (x, y + label_h))
            out.paste(im.resize((thumb_px, thumb_px), Image.LANCZOS), (x + view_px + pad, y + label_h))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment

    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.hidden.sampler import HiddenSampleSpec, sample_hidden
    from shadowgen.models.registry import load_sdxl

    sdxl = SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution)
    spec = HiddenSampleSpec.from_mapping(ex["sample"])
    out = cfg.paths.outputs / ex["output_subdir"]
    snapshot = config_to_dict(cfg)
    res = int(cfg.models.sdxl.resolution)
    rows = []
    for pname, prompt in ex["prompts"].items():
        for tname, tspec in ex["patterns"].items():
            pattern = make_pattern(tspec, res)
            ppath = save_png(pattern.expand(3, -1, -1), out / f"pattern_{tname}.png")
            cells = []
            for gname, gm in ex["guides"].items():
                guide = GuideSpec.from_mapping(gm)
                # a guide may override sampling fields (e.g. stop_frac: how long the pull runs)
                gspec = HiddenSampleSpec.from_mapping({**ex["sample"], **{k: gm[k] for k in ex["sample"] if k in gm}})
                for seed in ex["seeds"]:
                    t0 = time.monotonic()
                    img = sample_hidden(sdxl, str(prompt), str(ex["negative"]), pattern, guide, gspec,
                                        torch.Generator().manual_seed(int(seed)))
                    path = save_png(img.cpu(), out / pname / tname / f"{gname}_s{seed}.png")
                    cells.append((f"{gname} s{seed}", path))
                    append_record(cfg.paths.manifest, RunRecord(
                        ex["stage"], int(seed), {"run": snapshot, "prompt": pname, "pattern": tname, "guide": gname},
                        [str(path)], {}, runtime_s=time.monotonic() - t0, notes="every picture kept"))
                    print(f"{pname}/{tname}/{gname} s{seed}: {time.monotonic() - t0:.0f}s", flush=True)
            rows.append((f"{pname} / {tname}", ppath, cells))
    rep = ex["report"]
    sheet(rows, int(rep["view_px"]), int(rep["thumb_px"])).save(out / "sheet.png")
    print(f"sheet: {out / 'sheet.png'}")


if __name__ == "__main__":
    main()
