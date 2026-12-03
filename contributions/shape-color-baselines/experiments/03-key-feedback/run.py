"""Run the fixed 7012/7023 paired img2img experiment. Default to CPU preflight."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageDraw

from measurement import (
    HERE, MATCHING, PILOT, ROOT, baseline, build_mesh, decision, decode_key, digest,
    eligible, measure_mesh, read_spec, references,
)
from diagnose import write_csv
from voxel_mesh import read_obj, wall_shadow


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def provenance(inputs):
    files = [HERE / n for n in ("experiment.json", "run.py", "measurement.py")]
    files += [PILOT / n for n in ("pilot.json", "geometry.py", "evaluate.py")]
    files += [MATCHING / n for n in ("voxel_mesh.py", "diagnose.py")]
    return dict(files={p.relative_to(ROOT).as_posix(): digest(p) for p in files},
                input_rgb_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in inputs.items()})


def preflight(folder, key, bird, inputs, pilot):
    base, _ = baseline(folder, key, bird, pilot)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "identity.obj"
        rebuilt = build_mesh(decode_key(inputs["control"]), bird, path)
        with np.load(folder / "volumes.npz") as data:
            np.testing.assert_array_equal(rebuilt, data["B"])
        assert digest(path) == digest(folder / "baseline.obj")
        build_mesh(decode_key(inputs["feedback"]), bird, path)
        direct, _ = measure_mesh(path, decode_key(inputs["feedback"]), key, bird, pilot)
    print(json.dumps(dict(e02=base, feedback_without_sdxl=direct), indent=2))


def verified_raw(out, seed, arm, stamp, cfg):
    folder = out / "raw" / f"{seed}-{arm}"
    record = json.loads((folder / "record.json").read_bytes())
    if (record["provenance"] != stamp or record["seed"] != seed or record["arm"] != arm
            or record["png_sha256"] != digest(folder / "edit.png")
            or record["timesteps"] != cfg["expected_timesteps"]):
        raise ValueError(f"Raw output mismatch: {folder}")
    return folder / "edit.png", record


def generate(out, cfg, pilot, inputs, stamp):
    import diffusers
    import torch
    from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the paired SDXL run")
    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        pilot["model_id"], revision=pilot["revision"], variant=pilot["variant"], torch_dtype=torch.float16,
        use_safetensors=True, local_files_only=True, add_watermarker=False,
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for arm, image in inputs.items():
        image.save(out / f"input-{arm}.png")
    for i, seed in enumerate(cfg["edit_seeds"]):
        arms = ("control", "feedback") if i % 2 == 0 else ("feedback", "control")
        for arm in arms:
            folder = raw / f"{seed}-{arm}"
            if folder.exists():
                verified_raw(out, seed, arm, stamp, cfg)
                continue
            timesteps = []

            def step_end(pipe, step, t, kwargs):
                timesteps.append(int(t.item()))
                return kwargs

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            image = pipe(image=inputs[arm], prompt=pilot["prompts"]["key"],
                         negative_prompt=pilot["negative_prompt"], strength=cfg["strength"],
                         generator=torch.Generator(device="cpu").manual_seed(seed),
                         guidance_scale=pilot["guidance_scale"], num_inference_steps=pilot["num_inference_steps"],
                         eta=pilot["eta"], callback_on_step_end=step_end).images[0]
            torch.cuda.synchronize()
            if timesteps != cfg["expected_timesteps"] or image.size != (1024, 1024):
                raise RuntimeError(f"Unexpected SDXL schedule or output size: {timesteps}, {image.size}")
            with TemporaryDirectory(dir=raw) as tmp:
                staged = Path(tmp) / "sample"
                staged.mkdir()
                image.save(staged / "edit.png")
                json_file(staged / "record.json", dict(
                    seed=seed, arm=arm, timesteps=timesteps, provenance=stamp, seconds=time.perf_counter() - start,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), diffusers=diffusers.__version__, cuda=torch.version.cuda,
                    png_sha256=digest(staged / "edit.png"),
                ))
                staged.rename(folder)
            print(seed, arm, len(timesteps), flush=True)


def comparison(results, folder, inputs, records, samples):
    # Fixed angles and scale let a reader compare failures as well as successes.
    lines = [("E02", inputs["control"], folder / "baseline.obj"),
             ("mean, no SDXL", inputs["feedback"], results / "feedback-without-sdxl.obj")]
    for (seed, arm), (path, _) in records.items():
        with Image.open(path) as im:
            thumb = im.convert("RGB").resize((105, 105), Image.Resampling.BOX)
        obj = results / f"{seed}-{arm}.obj" if samples[seed, arm]["status"] == "ok" else None
        lines.append((f"{seed} {arm}", thumb, obj))
    board = Image.new("RGB", (865, 30 + 110 * len(lines)), "white")
    draw = ImageDraw.Draw(board)
    for x, title in zip((10, 145, 272, 475, 678), ("Seed / method", "2D key", "Mesh 0 deg", "Mesh +9 deg", "Mesh 90 deg")):
        draw.text((x, 8), title, fill="black")
    for i, (name, im, obj) in enumerate(lines):
        y = 30 + 110 * i
        draw.text((10, y + 40), name, fill="black")
        board.paste(im.resize((105, 105), Image.Resampling.BOX), (130, y))
        if obj is None:
            draw.text((275, y + 40), "Rejected (see samples.csv)", fill="black")
            continue
        vertices, faces = read_obj(obj)
        for x, angle in zip((249, 452, 655), (0, 9, 90)):
            shadow = wall_shadow(vertices, faces, angle, 129, 193)
            mask = Image.fromarray(np.where(shadow, 0, 255).astype(np.uint8))
            board.paste(mask.resize((161, 108), Image.Resampling.NEAREST), (x, y))
    board.save(results / "comparison.png")


def evaluate(out, cfg, pilot, folder, key, bird, inputs, stamp):
    samples, angles, records = {}, [], {}
    for seed in cfg["edit_seeds"]:
        for arm in inputs:
            path, record = verified_raw(out, seed, arm, stamp, cfg)
            records[seed, arm] = (path, record)
        c, t = (records[seed, arm][1] for arm in ("control", "feedback"))
        if any(c[k] != t[k] for k in ("timesteps", "device", "torch", "diffusers", "cuda")):
            raise ValueError(f"Unmatched pair: {seed}")
    environments = {(r["device"], r["torch"], r["diffusers"], r["cuda"]) for _, r in records.values()}
    if len(environments) != 1:
        raise ValueError("The experiment spans multiple runtime environments")
    results = out / "evaluation"
    results.mkdir(parents=True, exist_ok=True)
    base, base_angles = baseline(folder, key, bird, pilot)
    angles.extend(dict(arm="e02", seed=None, **r) for r in base_angles)

    def evaluate_image(image, name):
        edited = decode_key(image)
        obj = results / f"{name}.obj"
        build_mesh(edited, bird, obj)
        return measure_mesh(obj, edited, key, bird, pilot)

    direct, direct_angles = evaluate_image(inputs["feedback"], "feedback-without-sdxl")
    angles.extend(dict(arm="feedback_without_sdxl", seed=None, **r) for r in direct_angles)
    for (seed, arm), (path, _) in records.items():
        row = dict(seed=seed, arm=arm, status="ok")
        with Image.open(path) as image:
            try:
                values, points = evaluate_image(image, f"{seed}-{arm}")
            except ValueError as exc:
                row.update(status="rejected", reason=str(exc))
            else:
                row.update(values)
                angles.extend(dict(arm=arm, seed=seed, **r) for r in points)
        row["eligible"] = eligible(row, base, cfg)
        samples[seed, arm] = row
    summary, pairs = decision(samples, base, cfg)
    summary.update(e02=base, feedback_without_sdxl=direct, completed_images=len(records),
                   denoising_steps=sum(len(r["timesteps"]) for _, r in records.values()))
    write_csv(results / "samples.csv", list(samples.values()))
    write_csv(results / "angles.csv", angles)
    write_csv(results / "pairs.csv", pairs)
    comparison(results, folder, inputs, records, samples)
    json_file(results / "decision.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "generate", "score"), default="preflight", nargs="?")
    p.add_argument("--out", type=Path, default=ROOT / "runs/e03-key-feedback")
    args = p.parse_args()
    cfg, pilot, folder = read_spec()
    key, bird, inputs = references(folder)
    if args.stage == "preflight":
        return preflight(folder, key, bird, inputs, pilot)
    stamp = provenance(inputs)
    if args.stage == "generate":
        os.environ.setdefault("HF_HOME", str(ROOT / ".venv/huggingface"))
        os.environ["HF_HUB_OFFLINE"] = "1"
        return generate(args.out, cfg, pilot, inputs, stamp)
    evaluate(args.out, cfg, pilot, folder, key, bird, inputs, stamp)


if __name__ == "__main__":
    main()
