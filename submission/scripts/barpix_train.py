"""Train the bar-picture module on SD2 base: face photo in, bar picture out (the conversion the rule does).

  python -m shadowgen.gpu_guard -- python scripts/barpix_train.py --exp configs/stripes/barpix.yaml

Pairs come from ``stripes.barpairs`` (freely licensed photos and their line halftone). Model and loss are
``shadowink.cond_unet`` / ``shadowink.diffusion`` (condition latent concatenated to the UNet input, LoRA).
Writes under <outputs>/<output_subdir>/: checkpoint.safetensors (replaced at every save), previews/step-<n>.png
(rows = held-out photo | rule | model), train_log.jsonl, and one manifest record at the end.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from PIL import Image
from torch.utils.data import DataLoader

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.models.registry import load_sd2
from shadowgen.shadowink import cond_unet, diffusion
from shadowgen.stripes import barloss, barscore, colourloss
from shadowgen.stripes.wavebands import FAMILIES
from shadowgen.stripes.autocast import AutoCastSpec
from shadowgen.stripes.barpairs import BarPairDataset, CastSpec, Source, face_files, pair, style_from


def to_pil(t: torch.Tensor, px: int) -> Image.Image:
    a = (t.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    return Image.fromarray(a).resize((px, px), Image.LANCZOS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, tr, sm = cfg.experiment, cfg.experiment["train"], cfg.experiment["sample"]
    started = time.time()
    out = cfg.paths.outputs / ex["output_subdir"]
    (out / "previews").mkdir(parents=True, exist_ok=True)

    files = face_files(cfg.root / ex["data_dir"])
    held, train_files = files[: int(ex["holdout"])], files[int(ex["holdout"]):]
    size, layout, prompt = int(ex["size"]), style_from(ex), str(ex["prompt"])
    steps, batch_size = int(tr["steps"]), int(tr["batch_size"])
    # more photo groups (e.g. fruit photos beside the faces): each {dir, share, place, auto_prob}; see barpairs.Source
    sources = [Source(tuple(train_files), float(ex.get("share", 1.0)))] + [
        Source(tuple(face_files(cfg.root / m["dir"])), float(m["share"]),
               tuple(float(v) for v in m["place"]) if m.get("place") else None, float(m.get("auto_prob", 0.0)))
        for m in ex.get("more_data", [])]
    loader = DataLoader(BarPairDataset(train_files, size, ex["tone"], layout, prompt, cfg.seed, steps * batch_size,
                                       CastSpec.from_mapping(ex["cast"]) if ex.get("cast") else None, sources,
                                       AutoCastSpec.from_mapping(ex["auto_cast"]) if ex.get("auto_cast") else None),
                        batch_size=batch_size, shuffle=False, num_workers=int(tr["num_workers"]), drop_last=True)

    bundle = load_sd2(cfg)
    unet = bundle.unet
    trainable = cond_unet.build(unet, cond_unet.ModelSpec.from_mapping(ex["model"]))
    if tr.get("init"):                      # continue from an earlier run of this script
        cond_unet.load(unet, cfg.paths.outputs / tr["init"])
    image_spec = barloss.ImageLossSpec.from_mapping(tr["image"]) if tr.get("image") else None
    colour_spec = colourloss.ColourLossSpec.from_mapping(tr["colour"]) if tr.get("colour") else None
    bundle.vae.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    schedule = diffusion.Schedule(bundle.scheduler_config, cfg.device)
    null_text = diffusion.encode_text(bundle, [""])
    # one prompt per stroke family when the prompt names the colours ({colours}); else one prompt for all
    prompts = [prompt.format(colours=f.colours) for f in FAMILIES] if "{colours}" in prompt else [prompt]
    texts = diffusion.encode_text(bundle, prompts)
    text = texts[:1]                           # previews: held-out photos without a cast = the first family
    drops = diffusion.Drops(float(tr["drop_text"]), float(tr["drop_condition"]), float(tr["drop_both"]))
    optimizer = torch.optim.AdamW(trainable, lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]))
    warmup = int(tr["warmup_steps"])
    lr_at = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / max(1, warmup)))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.device.startswith("cuda"))
    generator = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
    spec = diffusion.SampleSpec.from_mapping(sm)
    held_pairs = [pair(p, size, ex["tone"], layout) for p in held]

    def preview(step: int) -> None:
        unet.eval()
        cond = torch.stack([torch.from_numpy(c) for c, _ in held_pairs]).to(cfg.device)
        lat = diffusion.sample(unet, schedule, diffusion.encode_image(bundle.vae, cond),
                               text.expand(len(held_pairs), -1, -1), null_text, spec,
                               torch.Generator(device=cfg.device).manual_seed(int(sm["seed"])))
        drawn = diffusion.decode_image(bundle.vae, lat)
        v = int(sm["thumb_px"])
        sheet = Image.new("RGB", (len(held_pairs) * v, 3 * v), "white")
        for i, (c, t) in enumerate(held_pairs):
            for row, img in enumerate([torch.from_numpy(c), torch.from_numpy(t), drawn[i]]):
                sheet.paste(to_pil(img, v), (i * v, row * v))
        sheet.save(out / "previews" / f"step-{step:06d}.png")
        sc = ex["score"]                      # held-out means: rule vs model (stripes.barscore)
        def means(pics):
            tone = [barscore.tone(p, c, size / int(px) / 2.0) for p, (c, _) in zip(pics, held_pairs) for px in sc["tone_sizes"]]
            return sum(tone) / len(tone), sum(barscore.structure(p, c) for p, (c, _) in zip(pics, held_pairs)) / len(pics)
        rule_m, model_m = means([t for _, t in held_pairs]), means([d.cpu().numpy() for d in drawn])
        print(f"held-out step {step}: rule tone {rule_m[0]:.3f} structure {rule_m[1]:.3f} | "
              f"model tone {model_m[0]:.3f} structure {model_m[1]:.3f}", flush=True)
        unet.train()

    unet.train()
    running, step = 0.0, 0
    for batch in loader:
        target = diffusion.encode_image(bundle.vae, batch["target"].to(cfg.device))
        condition = diffusion.encode_image(bundle.vae, batch["condition"].to(cfg.device))
        batch_text = texts[batch["family"].to(cfg.device) % len(prompts)]
        if colour_spec is not None:           # noise loss + the subject's own colour in the decoded picture
            loss, parts = colourloss.colour_loss(unet, bundle.vae, schedule, target, condition, batch_text, null_text,
                                                 batch["family"].to(cfg.device), drops, colour_spec, generator)
        elif image_spec is None:
            loss = diffusion.training_loss(unet, schedule, target, condition, batch_text, null_text, drops, generator)
        else:
            loss, parts = barloss.image_loss(unet, bundle.vae, schedule, target, condition,
                                             batch["condition"].to(cfg.device), batch_text, image_spec, generator)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, float(tr["max_grad_norm"]))
        scaler.step(optimizer)
        scaler.update()
        lr_at.step()
        step += 1
        running += float(loss.detach())
        if step % int(tr["log_every"]) == 0:
            record = {"step": step, "loss": running / int(tr["log_every"]), "elapsed_s": round(time.time() - started, 1)}
            if image_spec is not None or colour_spec is not None:
                record.update({k: round(v, 4) for k, v in parts.items()})
            running = 0.0
            with open(out / "train_log.jsonl", "a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(record, flush=True)
        if step % int(tr["preview_every"]) == 0 or step == steps:
            cond_unet.save(unet, out / "checkpoint.safetensors")
            preview(step)
            print(f"saved step {step}", flush=True)

    append_record(cfg.paths.manifest, RunRecord(
        ex["stage"], int(cfg.seed), {"run": config_to_dict(cfg), "train_files": [len(x.files) for x in sources]},
        [str(out / "checkpoint.safetensors")], {}, runtime_s=time.time() - started, notes=str(ex["notes"])))
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
