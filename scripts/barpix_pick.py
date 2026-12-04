"""Rank the drawn bar pictures by an automatic score and collect the top ones as candidates for people.

  python scripts/barpix_pick.py --exp configs/stripes/wavepix_fruit.yaml

Reads the pictures ``scripts/barpix_sample.py`` wrote under <outputs>/<apply.output_subdir>/ and ``apply.pick``:
``{count, groups, exclude}``. ``exclude`` lists ``apply.faces`` names people rejected. A group is a subject kind: every ``apply.faces`` name that is the group name or starts with
``<group>_``. Score = ``stripes.barscore.tone`` between the final picture and the lit photo it was drawn from, mean
over ``score.tone_sizes`` (the held-out score of ``scripts/barpix_train.py``). One picture per group (its best),
then the ``count`` groups with the highest score. Writes <output>/picked/: the pictures, sheet.png
(lit photo | picture, one row each), ranking.json (every picture's score) and one manifest record.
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
from shadowgen.stripes.autocast import AutoCastSpec, auto_cast
from shadowgen.stripes.barpairs import pair, style_from
from shadowgen.stripes.faces import prepared_colour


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
        path, cast = cfg.paths.outputs.parent / src["path"], src.get("cast")
        if cast == "auto":                      # the same light scripts/barpix_sample.py chose
            cast = auto_cast(prepared_colour(path, size, ex["tone"], src.get("box")),
                             AutoCastSpec.from_mapping(ap["auto_cast"]))
        elif cast is not None:
            cast = (np.array(cast["colour"], dtype=np.float32), float(cast["amount"]), int(cast["family"]))
        lit[name] = pair(path, size, ex["tone"], layout, box=src.get("box"), cast=cast)[0]
        for seed in ap["seeds"]:
            pic = as_array(Image.open(src_dir / name / f"s{int(seed)}.png"), size)
            score = float(np.mean([barscore.tone(pic, lit[name], size / px / 2.0) for px in tone_sizes]))
            rows.append({"group": group, "name": name, "seed": int(seed), "tone": round(score, 4)})

    rows.sort(key=lambda r: -r["tone"])
    best = {}
    for r in rows:                              # rows are sorted: the first of a group is its best
        best.setdefault(r["group"], r)
    chosen = list(best.values())[:count]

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
