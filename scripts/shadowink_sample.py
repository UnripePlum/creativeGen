"""Draw on rendered scenes with the trained module: every scene x subject x seed.

Usage:
  python -m shadowgen.gpu_guard -- python scripts/shadowink_sample.py --exp configs/shadowink/base.yaml

Writes <output_dir>/<run_name>/samples/<render.sample_dir_name>/<scene>/<subject>/s<seed>_{raw,lines,composite}.png,
one contact sheet per scene, and one manifest record per scene x subject. With
``sample.all_subjects`` every scene is tried with every trained category instead of its own
short list (the wide sweep that scripts/shadowink_rank.py orders). No selection is made here.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.models.registry import load_sd2
from shadowgen.report.sheets import contact_sheet
from shadowgen.shadowink import cond_unet, diffusion
from shadowgen.shadowink.pairs import PairSpec
from shadowgen.shadowink.render import Parts, RenderSpec, draw_scene, load_scene, sample_dir_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, sm = cfg.experiment, cfg.experiment["sample"]
    torch.set_num_threads(int(ex["cpu_threads"]))
    out = cfg.root / ex["output_dir"] / ex["run_name"]
    checkpoint = (cond_unet.latest_checkpoint(out / "checkpoints") if sm["checkpoint"] == "latest"
                  else cfg.root / Path(str(sm["checkpoint"])))

    bundle = load_sd2(cfg)
    cond_unet.build(bundle.unet, cond_unet.ModelSpec.from_mapping(ex["model"]))
    cond_unet.load(bundle.unet, checkpoint)
    bundle.unet.eval().requires_grad_(False)
    parts = Parts(bundle=bundle, schedule=diffusion.Schedule(bundle.scheduler_config, cfg.device),
                  pairs=PairSpec.from_mapping(ex["pairs"]))
    spec = RenderSpec(
        sample=diffusion.SampleSpec.from_mapping(sm),
        ink_low=float(sm["ink_low"]), ink_high=float(sm["ink_high"]),
    )
    seeds = [int(s) for s in sm["seeds"]]
    all_subjects = bool(sm["all_subjects"])
    sample_dir = out / "samples" / sample_dir_name(checkpoint, spec.sample, all_subjects, str(sm["label"]))

    for entry in sm["scenes"]:
        scene = load_scene(cfg.root / entry["layers"], cfg.device)
        grid, labels = [], []
        for subject in (ex["quickdraw"]["categories"] if all_subjects else entry["subjects"]):
            started = time.time()
            prompt = str(ex["prompt_template"]).format(subject=subject)
            drawn = draw_scene(parts, scene, prompt, seeds, spec,
                               sample_dir / scene.name / str(subject).replace(" ", "_"))
            grid.append([d.composite for d in drawn])
            labels.append(str(subject))
            append_record(
                cfg.paths.manifest,
                RunRecord(
                    stage=f"{ex['stage']}_sample",
                    seed=cfg.seed,
                    config=config_to_dict(cfg),
                    outputs=[str(p) for d in drawn for p in (d.raw, d.lines, d.composite)],
                    metrics={"object": scene.name, "subject": subject, "prompt": prompt,
                             "checkpoint": str(checkpoint), "layers": str(entry["layers"]),
                             "samples": [{"seed": d.seed, "ink_share": d.ink_share,
                                          "ink_on_shadow": d.ink_on_shadow} for d in drawn]},
                    runtime_s=time.time() - started,
                    peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
                    notes="every seed kept; no selection performed",
                ),
            )
        sheet = sample_dir / f"{scene.name}.png"
        contact_sheet(grid, labels, [f"seed {s}" for s in seeds], f"{scene.name} ({sample_dir.name})",
                      int(sm["thumb_px"])).save(sheet)
        print(f"{scene.name} -> {sheet}", flush=True)


if __name__ == "__main__":
    main()
