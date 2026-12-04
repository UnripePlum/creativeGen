"""Rank the drawn bar pictures by an automatic score and collect the top ones as candidates for people.

  python scripts/barpix_pick.py --exp configs/stripes/wavepix_fruit.yaml

Reads the pictures ``scripts/barpix_sample.py`` wrote under <outputs>/<apply.output_subdir>/ and ``apply.pick``:
``{count, groups, exclude, include}``. ``include`` lists groups people asked for: their best picture is added
after the ``count`` chosen by score. ``exclude`` lists ``apply.faces`` names people rejected. A group is a subject kind: every ``apply.faces`` name that is the group name or starts with
``<group>_``. Score = ``stripes.barscore.tone`` between the final picture and the lit photo it was drawn from, mean
over ``score.tone_sizes`` (the held-out score of ``scripts/barpix_train.py``). One picture per group (its best),
then the ``count`` groups with the highest score. Writes <output>/picked/: the pictures, sheet.png
(lit photo | picture, one row each), sizes_<picture>.png and sizes.png (the picture large and, beside it, shrunk
to ``pick.small_px``; arranging only, no photo), ranking.json (every picture's score) and one manifest record.
The score measures light and dark only; the candidates are for people to accept or replace.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
from PIL import Image

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.stripes import barscore
from shadowgen.stripes.autocrop import view_of
from shadowgen.stripes.barpairs import pair, style_from


def as_array(img: Image.Image, size: int) -> np.ndarray:
    """(3, size, size) float in [0, 1]."""
    return np.asarray(img.convert("RGB").resize((size, size), Image.LANCZOS), dtype=np.float32).transpose(2, 0, 1) / 255.0


def as_image(a: np.ndarray, px: int) -> Image.Image:
    return Image.fromarray((np.clip(a, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS)


def group_of(name: str, groups: list[str]) -> str | None:
    return next((g for g in groups if name == g or name.startswith(g + "_")), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, ap = cfg.experiment, cfg.experiment["apply"]
    pick, started = ap["pick"], time.time()
    groups, count = [str(g) for g in pick["groups"]], int(pick["count"])
    excluded = {str(n) for n in pick.get("exclude", [])}
    src_dir = cfg.paths.outputs / ap["output_subdir"]
    out = src_dir / "picked"
    size, layout, tone_sizes = int(ex["size"]), style_from(ex), [int(p) for p in ex["score"]["tone_sizes"]]

    rows, lit = [], {}
    for name, src in ap["faces"].items():
        group = group_of(name, groups)
        if group is None or name in excluded:
            continue
        src = {"path": src} if isinstance(src, str) else dict(src)
        path = cfg.paths.outputs.parent / src["path"]
        view = view_of(path, size, ex["tone"], src, ap)        # the same light and cut scripts/barpix_sample.py chose
        lit[name] = pair(path, size, ex["tone"], layout, box=view.box, cast=view.cast)[0]
        for seed in ap["seeds"]:
            pic = as_array(Image.open(src_dir / name / f"s{int(seed)}.png"), size)
            score = float(np.mean([barscore.tone(pic, lit[name], size / px / 2.0) for px in tone_sizes]))
            rows.append({"group": group, "name": name, "seed": int(seed), "tone": round(score, 4)})

    rows.sort(key=lambda r: -r["tone"])
    best = {}
    for r in rows:                              # rows are sorted: the first of a group is its best
        best.setdefault(r["group"], r)
    chosen = list(best.values())[:count]
    chosen += [best[g] for g in pick.get("include", []) if g in best and best[g] not in chosen]  # asked for by people

    if out.exists():                            # an earlier choice must not stay beside the new one
        shutil.rmtree(out)
    out.mkdir(parents=True)
    v = int(ap["out_px"]) // 2
    sheet = Image.new("RGB", (2 * v, len(chosen) * v), "white")
    files = []
    for i, r in enumerate(chosen):
        final = src_dir / r["name"] / f"s{r['seed']}.png"
        files.append(out / f"{i + 1}_{r['name']}_seed{r['seed']}.png")
        shutil.copyfile(final, files[-1])
        sheet.paste(as_image(lit[r["name"]], v), (0, i * v))
        sheet.paste(Image.open(final).convert("RGB").resize((v, v), Image.LANCZOS), (v, i * v))
    sheet.save(out / "sheet.png")
    if "small_px" in pick:                      # the picture large and small side by side, without the photo
        small, gap = int(pick["small_px"]), int(pick["gap_px"])
        big = int(ap["out_px"])
        both = Image.new("RGB", (big + 2 * gap + small, len(chosen) * (big + gap) - gap), "white")
        for i, f in enumerate(files):
            im = Image.open(f).convert("RGB")
            one = Image.new("RGB", (both.width, big), "white")
            one.paste(im, (0, 0))
            one.paste(im.resize((small, small), Image.LANCZOS), (big + gap, (big - small) // 2))
            one.save(out / f"sizes_{f.name}")
            both.paste(one, (0, i * (big + gap)))
        both.save(out / "sizes.png")
    (out / "ranking.json").write_text(json.dumps({"chosen": chosen, "all": rows}, indent=1))
    append_record(cfg.paths.manifest, RunRecord(
        f"{ap['stage']}_pick", int(cfg.seed), {"run": config_to_dict(cfg), "considered": len(rows)},
        [str(f) for f in files] + [str(out / "sheet.png")], {f"{r['name']}_s{r['seed']}": r["tone"] for r in chosen},
        runtime_s=time.time() - started,
        notes="candidates by automatic tone score, best picture of each subject kind; people accept or replace"))
    for r in chosen:
        print(r, flush=True)
    print("sheet:", out / "sheet.png", flush=True)


if __name__ == "__main__":
    main()
