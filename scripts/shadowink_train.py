"""Train the shadow-conditioned drawing module on Stable Diffusion 2 base.

Usage:
  python -m shadowgen.gpu_guard -- python scripts/shadowink_train.py --exp configs/shadowink/base.yaml

Writes under <output_dir>/<run_name>/: checkpoints/step-<n>.safetensors, previews/step-<n>/
(the module drawing on rendered scenes), train_log.jsonl, and one manifest record at the end.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from torch.utils.data import DataLoader

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.models.registry import load_sd2
from shadowgen.report.sheets import contact_sheet
from shadowgen.shadowink import cond_unet, diffusion
from shadowgen.shadowink.dataset import PairDataset, load_sketches
from shadowgen.shadowink.pairs import PairSpec
from shadowgen.shadowink.render import Parts, RenderSpec, draw_scene, load_scene


def render_spec(sample: dict) -> RenderSpec:
    return RenderSpec(
        sample=diffusion.SampleSpec.from_mapping(sample),
        ink_low=float(sample["ink_low"]),
        ink_high=float(sample["ink_high"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, tr, sm = cfg.experiment, cfg.experiment["train"], cfg.experiment["sample"]
    torch.set_num_threads(int(ex["cpu_threads"]))
    started = time.time()
    out = cfg.root / ex["output_dir"] / ex["run_name"]
    out.mkdir(parents=True, exist_ok=True)

    pair_spec = PairSpec.from_mapping(ex["pairs"])
    sketches, subjects = load_sketches(cfg.root / ex["data_dir"], ex["quickdraw"]["categories"])
    steps, batch_size, accum = int(tr["steps"]), int(tr["batch_size"]), int(tr["grad_accum"])
    dataset = PairDataset(sketches, subjects, pair_spec, str(ex["prompt_template"]), cfg.seed,
                          steps * batch_size * accum)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=int(tr["num_workers"]),
                        drop_last=True, persistent_workers=int(tr["num_workers"]) > 0)

    bundle = load_sd2(cfg)
    unet = bundle.unet
    trainable = cond_unet.build(unet, cond_unet.ModelSpec.from_mapping(ex["model"]))
    if bool(tr["gradient_checkpointing"]):
        unet.enable_gradient_checkpointing()
    schedule = diffusion.Schedule(bundle.scheduler_config, cfg.device)
    parts = Parts(bundle=bundle, schedule=schedule, pairs=pair_spec)
    null_text = diffusion.encode_text(bundle, [""])
    drops = diffusion.Drops(float(tr["drop_text"]), float(tr["drop_condition"]), float(tr["drop_both"]))

    optimizer = torch.optim.AdamW(trainable, lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]))
    warmup = int(tr["warmup_steps"])
    lr_at = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, warmup)))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.device.startswith("cuda"))
    generator = torch.Generator(device=cfg.device).manual_seed(cfg.seed)

    preview_scenes = [(load_scene(cfg.root / s["layers"], cfg.device), str(s["subjects"][0]))
                      for s in list(sm["scenes"])[: int(sm["preview_scenes"])]]
    spec = render_spec(sm)

    def preview(step: int) -> None:
        unet.eval()
        grid, labels = [], []
        for scene, subject in preview_scenes:
            prompt = str(ex["prompt_template"]).format(subject=subject)
            drawn = draw_scene(parts, scene, prompt, list(sm["seeds"]), spec,
                               out / "previews" / f"step-{step:06d}" / f"{scene.name}_{subject}")
            grid += [[d.raw for d in drawn], [d.composite for d in drawn]]
            labels += [f"{scene.name}/{subject} raw", f"{scene.name}/{subject}"]
        sheet = contact_sheet(grid, labels, [f"seed {s}" for s in sm["seeds"]], f"step {step}", int(sm["thumb_px"]))
        sheet.save(out / "previews" / f"step-{step:06d}.png")
        unet.train()

    unet.train()
    log_path = out / "train_log.jsonl"
    checkpoints, running, step = [], 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for n, batch in enumerate(loader):
        target = diffusion.encode_image(bundle.vae, batch["target"].to(cfg.device))
        condition = diffusion.encode_image(bundle.vae, batch["condition"].to(cfg.device))
        text = diffusion.encode_text(bundle, batch["prompt"])
        loss = diffusion.training_loss(unet, schedule, target, condition, text, null_text, drops, generator)
        scaler.scale(loss / accum).backward()
        running += float(loss.detach())
        if (n + 1) % accum:
            continue
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, float(tr["max_grad_norm"]))
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        lr_at.step()
        step += 1
        if step % int(tr["log_every"]) == 0:
            record = {"step": step, "loss": running / (int(tr["log_every"]) * accum),
                      "elapsed_s": round(time.time() - started, 1)}
            running = 0.0
            with open(log_path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(record, flush=True)
        if step % int(tr["save_every"]) == 0 or step == steps:
            checkpoints.append(cond_unet.save(unet, out / "checkpoints" / cond_unet.checkpoint_name(step)))
        if step % int(tr["preview_every"]) == 0 or step == steps:
            preview(step)

    append_record(
        cfg.paths.manifest,
        RunRecord(
            stage=f"{ex['stage']}_train",
            seed=cfg.seed,
            config=config_to_dict(cfg),
            outputs=[str(p) for p in checkpoints],
            metrics={"steps": step, "sketches": len(sketches), "trainable_params": sum(p.numel() for p in trainable)},
            runtime_s=time.time() - started,
            peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
            notes="condition-concat + LoRA on SD2 base, trained on Quick, Draw! pairs; no selection performed",
        ),
    )


if __name__ == "__main__":
    main()
