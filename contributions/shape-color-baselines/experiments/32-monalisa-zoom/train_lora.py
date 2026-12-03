"""Fine-tune SDXL attention adapters on one public-domain painting."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from lora import CAPTION, RANK, attach
from render import HEIGHT, WIDTH, MODEL, REVISION, encode, model, rgb_tensor

from diffusers import DDPMScheduler
from peft import get_peft_model_state_dict
from PIL import Image, ImageOps
from safetensors.torch import save_file
import torch
from torch.nn import functional as F


SOURCE = "https://commons.wikimedia.org/wiki/File:Mona_Lisa,_by_Leonardo_da_Vinci,_from_C2RMF_retouched.jpg"
LR, TRAIN_SEED = 1e-4, 20261202


def cached_inputs(pipe, source, width, height):
    with Image.open(source) as image:
        rgb = ImageOps.fit(image.convert("RGB"), (width, height), Image.Resampling.LANCZOS)
    with torch.no_grad():
        pipe.vae.to("cuda", dtype=torch.float32).eval()
        latent = encode(pipe, rgb_tensor(rgb)).half()
        pipe.vae.to("cpu")
        pipe.text_encoder.to("cuda").eval()
        pipe.text_encoder_2.to("cuda").eval()
        tokens, _, pooled, _ = pipe.encode_prompt(CAPTION, device="cuda", do_classifier_free_guidance=False)
        pipe.text_encoder.to("cpu")
        pipe.text_encoder_2.to("cpu")
    time_ids = latent.new_tensor([[height, width, 0, 0, height, width]])
    return latent, tokens, dict(text_embeds=pooled, time_ids=time_ids)


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.manual_seed(TRAIN_SEED)
    pipe = model()
    latent, tokens, other_conditions = cached_inputs(pipe, args.source, args.width, args.height)
    pipe.unet.requires_grad_(False)
    attach(pipe.unet)
    pipe.unet.to("cuda").train()
    pipe.unet.enable_gradient_checkpointing()
    weights = [parameter for parameter in pipe.unet.parameters() if parameter.requires_grad]
    assert weights
    for parameter in weights:
        parameter.data = parameter.data.float()

    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    optimizer = torch.optim.AdamW(weights, lr=LR)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    checkpoints = {100, 200, 400, args.steps}
    logs = []
    manifest = dict(model=MODEL, revision=REVISION, source=SOURCE, media="C2RMF public-domain reproduction",
                    source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(), caption=CAPTION,
                    size=[args.width, args.height], seed=TRAIN_SEED, learning_rate=LR, rank=RANK,
                    batch_size=1, steps=args.steps)
    (args.output / "training.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for step in range(1, args.steps + 1):
        noise = torch.randn_like(latent)
        timestep = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device="cuda")
        noised = scheduler.add_noise(latent, noise, timestep)
        target = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(latent, noise, timestep)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            predicted = pipe.unet(noised, timestep, encoder_hidden_states=tokens,
                                  added_cond_kwargs=other_conditions, return_dict=False)[0]
            loss = F.mse_loss(predicted.float(), target.float())
        if not loss.isfinite():
            raise RuntimeError(f"Nonfinite loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(weights, 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 20 == 0 or step in checkpoints:
            record = dict(step=step, loss=loss.item(), gradient_norm=norm.item(),
                          seconds=round(time.monotonic() - started, 2),
                          allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                          reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
            logs.append(record)
            (args.output / "progress.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
            print(record, flush=True)
        if step in checkpoints:
            state = get_peft_model_state_dict(pipe.unet)
            save_file({key: value.detach().cpu().contiguous() for key, value in state.items()},
                      args.output / f"step-{step:03d}.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    main(parser.parse_args())
