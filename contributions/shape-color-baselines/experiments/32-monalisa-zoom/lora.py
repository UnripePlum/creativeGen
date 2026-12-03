"""Generate a portrait from text, a seed, and an optional team-trained adapter."""

import argparse
from functools import wraps
import json
from pathlib import Path

from render import HEIGHT, WIDTH, MODEL, REVISION, decode, model, to_image

from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file
import torch


CAPTION = "Mona Lisa by Leonardo da Vinci"
RANK = 8
SEEDS = (94, 391)


def attach(unet):
    config = LoraConfig(
        r=RANK,
        lora_alpha=RANK,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    unet.add_adapter(config)


def traced_generate(pipe, seed, trace_steps):
    scheduler_step = pipe.scheduler.step
    call = 0
    states = {}

    @wraps(scheduler_step)
    def record(*args, **kwargs):
        nonlocal call
        call += 1
        return_dict = kwargs.get("return_dict", True)
        kwargs["return_dict"] = True
        output = scheduler_step(*args, **kwargs)
        if call in trace_steps:
            states[call] = output.pred_original_sample.detach().cpu()
        return output if return_dict else (output.prev_sample, output.pred_original_sample)

    if trace_steps:
        pipe.scheduler.step = record
    try:
        image = pipe(prompt=CAPTION, width=WIDTH, height=HEIGHT, num_inference_steps=28,
                     guidance_scale=6.0, generator=torch.Generator().manual_seed(seed)).images[0]
    finally:
        if trace_steps:
            pipe.scheduler.step = scheduler_step
    assert set(states) == set(trace_steps)
    return image, states


def main(output: Path, checkpoints: list[Path], seeds: list[int], trace_steps=()):
    output.mkdir(parents=True, exist_ok=True)
    pipe = model()
    attach(pipe.unet)
    pipe.enable_model_cpu_offload()
    jobs = checkpoints if trace_steps else [None, *checkpoints]
    records = []
    for checkpoint in jobs:
        name = checkpoint.stem if checkpoint else "base"
        if checkpoint is None:
            pipe.unet.disable_adapters()
        else:
            state = load_file(checkpoint)
            result = set_peft_model_state_dict(pipe.unet, state, adapter_name="default")
            if result.unexpected_keys:
                raise ValueError(f"Unexpected adapter keys in {checkpoint}: {result.unexpected_keys}")
            pipe.unet.enable_adapters()
        for seed in seeds:
            photo, states = traced_generate(pipe, seed, trace_steps)
            file = f"{name}-{seed}.png"
            photo.save(output / file)
            if states:
                pipe.vae.to("cuda", dtype=torch.float32)
                with torch.no_grad():
                    for tick, state in states.items():
                        to_image(decode(pipe.vae, state.to("cuda"))).save(output / f"{name}-{seed}-step-{tick:02d}.png")
                pipe.vae.to("cpu", dtype=torch.float16)
            records.append(dict(file=file, checkpoint=checkpoint.name if checkpoint else None, seed=seed))
            print(file, flush=True)
    settings = dict(model=MODEL, revision=REVISION, size=[WIDTH, HEIGHT], steps=28, guidance=6.0,
                    prompt=CAPTION, outputs=records, trace_steps=trace_steps)
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--trace", type=int, nargs="+", default=[])
    args = parser.parse_args()
    main(args.output, args.checkpoints, args.seeds, args.trace)
