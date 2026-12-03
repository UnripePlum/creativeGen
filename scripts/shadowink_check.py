"""Check the trained module on its own training distribution: condition | target | samples.

Usage:
  python -m shadowgen.gpu_guard -- python scripts/shadowink_check.py --exp configs/shadowink/base.yaml

Draws ``check.count`` training-style pairs (the same builder as training, a separate seed
stream), samples from each condition with the configured guidance, and writes one sheet to
<output_dir>/<run_name>/check/<checkpoint>.png. If these rows do not look like their targets,
the module has not learned its own data; if they do and rendered scenes still fail, the gap
is between the training pairs and real cast shadows. Diagnostic only; nothing is selected.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.models.registry import load_sd2
from shadowgen.report.images import save_png
from shadowgen.report.sheets import contact_sheet
from shadowgen.shadowink import cond_unet, diffusion
from shadowgen.shadowink.dataset import PairDataset, load_sketches
from shadowgen.shadowink.pairs import PairSpec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, sm, ck = cfg.experiment, cfg.experiment["sample"], cfg.experiment["check"]
    torch.set_num_threads(int(ex["cpu_threads"]))
    out = cfg.root / ex["output_dir"] / ex["run_name"]
    checkpoint = (cond_unet.latest_checkpoint(out / "checkpoints") if sm["checkpoint"] == "latest"
                  else cfg.root / Path(str(sm["checkpoint"])))

    sketches, subjects = load_sketches(cfg.root / ex["data_dir"], ex["quickdraw"]["categories"])
    count = int(ck["count"])
    dataset = PairDataset(sketches, subjects, PairSpec.from_mapping(ex["pairs"]),
                          str(ex["prompt_template"]), int(ck["seed"]), count)

    bundle = load_sd2(cfg)
    cond_unet.build(bundle.unet, cond_unet.ModelSpec.from_mapping(ex["model"]))
    cond_unet.load(bundle.unet, checkpoint)
    bundle.unet.eval().requires_grad_(False)
    schedule = diffusion.Schedule(bundle.scheduler_config, cfg.device)
    spec = diffusion.SampleSpec.from_mapping(sm)
    null_text = diffusion.encode_text(bundle, [""])
    seeds = [int(s) for s in ck["seeds"]]

    work = out / "check" / f"{checkpoint.stem}_{spec.tag}"
    grid, labels = [], []
    for n in range(count):
        item = dataset[n]
        row = [save_png(item["condition"], work / f"{n:02d}_condition.png"),
               save_png(item["target"], work / f"{n:02d}_target.png")]
        condition = diffusion.encode_image(bundle.vae, item["condition"][None].to(cfg.device))
        text = diffusion.encode_text(bundle, [item["prompt"]])
        for seed in seeds:
            generator = torch.Generator(device=cfg.device).manual_seed(seed)
            latents = diffusion.sample(bundle.unet, schedule, condition, text, null_text, spec, generator)
            row.append(save_png(diffusion.decode_image(bundle.vae, latents)[0], work / f"{n:02d}_s{seed}.png"))
        grid.append(row)
        labels.append(item["prompt"].split(" of a ")[-1].split(" on ")[0])
    sheet = work.parent / f"{work.name}.png"
    contact_sheet(grid, labels, ["condition", "target", *[f"seed {s}" for s in seeds]],
                  f"{ex['run_name']} {work.name}: training-style conditions", int(ck["thumb_px"])).save(sheet)
    print(f"sheet -> {sheet}", flush=True)


if __name__ == "__main__":
    main()
