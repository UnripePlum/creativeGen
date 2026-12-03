"""Hide a word in generated scenes: generate every scene x seed, score, rank, preview.

Writes <output_subdir>/<TEXT>/<scene>/s<seed>.png, pattern.png, scores.jsonl (all pictures, ranked),
preview_top.png (top_k by the automatic score) and preview_all.png, plus one manifest record per
picture. Pictures that already exist are scored again but not regenerated. People choose the result.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.hidden.guide import GuideSpec, make_pattern
from shadowgen.hidden.preview import preview
from shadowgen.hidden.score import ReadProbe, ScoreWeights, TextProbe, combine, legibility, shrink
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png


def load_png(path: Path) -> torch.Tensor:
    import numpy as np
    a = np.asarray(Image.open(path).convert("RGB"), dtype="float32") / 255.0
    return torch.from_numpy(a).permute(2, 0, 1)


def generate_missing(cfg, ex, pattern: torch.Tensor, out: Path) -> dict[tuple[str, int], float]:
    todo = [(s, int(seed)) for s in ex["scenes"] for seed in ex["seeds"] if not (out / s / f"s{seed}.png").exists()]
    if not todo:
        return {}
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.hidden.sampler import HiddenSampleSpec, sample_hidden
    from shadowgen.models.registry import load_sdxl

    sdxl = SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution)
    guide, spec = GuideSpec.from_mapping(ex["guide"]), HiddenSampleSpec.from_mapping(ex["sample"])
    times = {}
    for scene, seed in todo:
        t0 = time.monotonic()
        img = sample_hidden(sdxl, str(ex["scenes"][scene]["prompt"]), str(ex["negative"]), pattern, guide, spec,
                            torch.Generator().manual_seed(seed))
        save_png(img.cpu(), out / scene / f"s{seed}.png")
        times[(scene, seed)] = time.monotonic() - t0
        print(f"{scene} s{seed}: {times[(scene, seed)]:.0f}s", flush=True)
    del sdxl
    torch.cuda.empty_cache()
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    text = str(ex["text"])
    out = cfg.paths.outputs / ex["output_subdir"] / re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    res = int(cfg.models.sdxl.resolution)
    pattern = make_pattern({**ex["pattern"], "text": text}, res)
    save_png(pattern.expand(3, -1, -1), out / "pattern.png")
    times = generate_missing(cfg, ex, pattern, out)

    from shadowgen.metrics.clip_score import ClipScorer
    sc = ex["score"]
    scorer = ClipScorer(sc["clip"]["model"], sc["clip"]["pretrained"], cfg.device, None)
    weights = ScoreWeights.from_mapping(sc["weights"])
    reader = ReadProbe(scorer, sc["text_templates"], text, sc["distractors"])
    rows = []
    for scene, sm in ex["scenes"].items():
        probe = TextProbe(scorer, sc["text_templates"], sc["scene_templates"], text, str(sm["name"]))
        paths = [out / scene / f"s{int(seed)}.png" for seed in ex["seeds"]]
        imgs = [load_png(p) for p in paths]
        p_full = probe.p_text(imgs)
        p_thumb = reader.p_read([shrink(im, int(sc["thumb_px"])) for im in imgs])
        for seed, path, im, pf, pt in zip(ex["seeds"], paths, imgs, p_full, p_thumb):
            leg = legibility(im, pattern, int(sc["legible_px"]))
            rows.append({"scene": scene, "seed": int(seed), "path": str(path), "legible": round(leg, 4),
                         "p_thumb": round(float(pt), 4), "p_full": round(float(pf), 4),
                         "score": round(combine(leg, float(pt), float(pf), weights), 4)})
    rows.sort(key=lambda r: -r["score"])

    snapshot = config_to_dict(cfg)
    with open(out / "scores.jsonl", "w") as f:
        for rank, r in enumerate(rows, 1):
            f.write(json.dumps({"rank": rank, **r}) + "\n")
            append_record(cfg.paths.manifest, RunRecord(
                ex["stage"], r["seed"], {"run": snapshot, "text": text, "scene": r["scene"]}, [r["path"]],
                {k: r[k] for k in ("legible", "p_thumb", "p_full", "score")},
                runtime_s=times.get((r["scene"], r["seed"])),
                notes=f"auto rank {rank}/{len(rows)}; ranking only, people choose"))

    rep = ex["report"]
    label = lambda r: f"#{rows.index(r) + 1} {r['scene']} s{r['seed']}  score {r['score']:.2f}  " \
                      f"read@small {r['p_thumb']:.2f}  text@full {r['p_full']:.2f}"
    args = (int(rep["view_px"]), int(rep["thumb_px"]), int(rep["small_px"]), int(rep["cols"]))
    preview([(label(r), Path(r["path"])) for r in rows[: int(rep["top_k"])]], *args).save(out / "preview_top.png")
    preview([(label(r), Path(r["path"])) for r in rows], *args).save(out / "preview_all.png")
    for r in rows[: int(rep["top_k"])]:
        print(label(r))
    print(f"preview: {out / 'preview_top.png'}")


if __name__ == "__main__":
    main()
