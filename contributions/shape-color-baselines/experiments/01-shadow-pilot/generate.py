import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, default=Path("experiments/01-shadow-pilot/pilot.json"))
parser.add_argument("--run", type=Path, default=Path("runs/e01"))
args = parser.parse_args()
config_path = args.config
config_bytes = config_path.read_bytes()
cfg = json.loads(config_bytes)
cfg_hash = hashlib.sha256(config_bytes).hexdigest()
raw = args.run / "raw"
raw.mkdir(parents=True, exist_ok=True)
start_load = time.perf_counter()
pipe = StableDiffusionXLPipeline.from_pretrained(
    cfg["model_id"], revision=cfg["revision"], variant=cfg["variant"],
    torch_dtype=torch.float16, use_safetensors=True, add_watermarker=False,
)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe.enable_model_cpu_offload()
pipe.set_progress_bar_config(disable=True)
print("load_seconds", time.perf_counter() - start_load, flush=True)
for i in range(len(cfg["seeds"]["key"])):
    for subject, prompt in cfg["prompts"].items():
        seed = cfg["seeds"][subject][i]
        png = raw / f"{subject}-{seed}.png"
        record = png.with_suffix(".json")
        if png.exists() and record.exists():
            old = json.loads(record.read_text(encoding="utf-8"))
            if old["config_sha256"] != cfg_hash or old["png_sha256"] != hashlib.sha256(png.read_bytes()).hexdigest():
                raise RuntimeError(f"Existing output differs: {png}. Use a new run directory.")
            continue
        if png.exists() or record.exists():
            raise RuntimeError(f"Incomplete pair of files: {png}. Archive the partial attempt before retry.")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = pipe(
            prompt=prompt, negative_prompt=cfg["negative_prompt"],
            generator=torch.Generator(device="cpu").manual_seed(seed),
            width=cfg["width"], height=cfg["height"], guidance_scale=cfg["guidance_scale"],
            num_inference_steps=cfg["num_inference_steps"], eta=cfg["eta"],
        ).images[0]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        image.save(png)
        info = dict(subject=subject, seed=seed, prompt=prompt, config_sha256=cfg_hash,
                    png_sha256=hashlib.sha256(png.read_bytes()).hexdigest(), seconds=elapsed,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
        record.write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(png, round(elapsed, 1), flush=True)
