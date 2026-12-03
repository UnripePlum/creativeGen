"""Team-trained LoRA on the SDXL base UNet for the ROK Army uniform look (training-data rules: freely licensed
photos only, listed in the dataset manifest). Adapters are ``shadowink.lora`` (written here, after Hu et al.).

Contract
--------
``LoraTrainSpec(rank, alpha, targets, steps, lr, resolution, crop_min_frac, save_every)``.
``random_square(img, size, min_frac, rng) -> (3, size, size)``: a random square crop covering at least
``min_frac`` of the shorter side, resized to ``size``; ``img`` a PIL image.
``train_lora(sdxl, images, caption, spec, generator, log, save) -> None``: epsilon-prediction MSE on random
crops of ``images`` (PIL list) with one fixed caption; text embeddings are computed once. ``save(step, state)``
is called every ``save_every`` steps and at the end with the adapter state dict.
``apply_lora(unet, state, rank, alpha, targets, scale=1.0)``: inject adapters and load ``state``; ``scale``
multiplies the trained update (0 = base model).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from shadowgen.shadowink.lora import adapter_parameters, adapter_state, inject, load_adapter_state


@dataclass(frozen=True)
class LoraTrainSpec:
    rank: int
    alpha: float
    targets: tuple[str, ...]
    steps: int
    lr: float
    resolution: int
    crop_min_frac: float
    save_every: int

    @classmethod
    def from_mapping(cls, m: Mapping) -> "LoraTrainSpec":
        return cls(int(m["rank"]), float(m["alpha"]), tuple(m["targets"]), int(m["steps"]), float(m["lr"]),
                   int(m["resolution"]), float(m["crop_min_frac"]), int(m["save_every"]))


def random_square(img, size: int, min_frac: float, rng: random.Random) -> torch.Tensor:
    w, h = img.size
    side = int(min(w, h) * rng.uniform(min_frac, 1.0))
    x, y = rng.randint(0, w - side), rng.randint(0, h - side)
    crop = img.crop((x, y, x + side, y + side)).convert("RGB").resize((size, size))
    if rng.random() < 0.5:
        crop = crop.transpose(0)   # horizontal flip
    return torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1)


def train_lora(sdxl, images: Sequence, caption: str, spec: LoraTrainSpec, generator: torch.Generator,
               log: Callable[[str], None], save: Callable[[int, dict], None]) -> None:
    unet = sdxl.b.unet
    cond = sdxl.text(caption, "")          # [negative(unused), positive]
    emb, pooled, ids = cond.embeds[1:2], cond.pooled[1:2], cond.time_ids[1:2].clone()
    r = spec.resolution
    ids[:] = torch.tensor([r, r, 0, 0, r, r], dtype=ids.dtype)
    inject(unet, spec.rank, spec.alpha, spec.targets)
    params = adapter_parameters(unet)
    for p in params:
        p.requires_grad_(True)
    unet.enable_gradient_checkpointing()
    unet.train()
    opt = torch.optim.AdamW(params, lr=spec.lr, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler()
    sched = sdxl.scheduler()
    abar = sched.alphas_cumprod.to(sdxl.device)
    rng = random.Random(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
    for step in range(1, spec.steps + 1):
        x = random_square(rng.choice(images), r, spec.crop_min_frac, rng)
        with torch.no_grad():
            z0 = sdxl.encode(x)
        t = torch.randint(0, abar.numel(), (1,), generator=generator).to(sdxl.device)
        noise = torch.randn(z0.shape, generator=generator).to(sdxl.device)
        a = abar[t].view(1, 1, 1, 1)
        zt = a.sqrt() * z0 + (1 - a).sqrt() * noise
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(zt.half(), t, encoder_hidden_states=emb,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}).sample
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        # The UNet runs in half precision: without loss scaling its small gradients underflow to zero or noise,
        # and Adam turns that noise into a random walk of the adapters (barface_lora_v1: pictures of pure noise).
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 50 == 0:
            log(f"step {step} loss {loss.item():.4f}")
        if step % spec.save_every == 0 or step == spec.steps:
            save(step, adapter_state(unet))
    unet.eval()


def apply_lora(unet, state: Mapping[str, torch.Tensor], rank: int, alpha: float, targets: Sequence[str],
               scale: float = 1.0) -> None:
    inject(unet, rank, alpha, targets)
    load_adapter_state(unet, state)
    if scale != 1.0:
        with torch.no_grad():
            for name, mod in unet.named_modules():
                if hasattr(mod, "up") and hasattr(mod, "down") and hasattr(mod, "scale"):
                    mod.scale = mod.scale * scale
