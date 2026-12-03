"""Stripe picture hiding a face, both generated together in one run from two prompts and a seed.

  python -m shadowgen.gpu_guard -- python scripts/stripe_cogen.py --exp configs/stripes/bars_cogen.yaml

``stripes.cogen``: no stored face image and no face-made layout. Each scene overrides ``sample``. Writes
<scene>/s<seed>.png (the picture) and <scene>/face_s<seed>.png (the face sample of the same run, for scoring
and for the rule baseline only), one manifest record per picture. People judge.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.images import save_png
from shadowgen.stripes.encode import vertical_stripes


def even_stripes(n: int, count: int, frac: float) -> torch.Tensor:
    """(1, n, n) plain vertical stripes, all the same width (``frac`` of the period). Carries no face."""
    return torch.from_numpy(vertical_stripes(np.zeros((n, n)), n // count, frac, frac, "left", "pixel")
                            .astype(np.float32)[None])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    out = cfg.paths.outputs / ex["output_subdir"]
    n = int(cfg.models.sdxl.resolution)
    scenes = {name: dict(ex["sample"], **dict(over or {})) for name, over in ex["scenes"].items()}
    jobs = [(name, int(s)) for name in scenes for s in ex["seeds"] if not (out / name / f"s{int(s)}.png").exists()]
    if not jobs:
        return
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.models.registry import load_sdxl
    from shadowgen.stripes.cogen import CoGenSpec, sample_cogenerated

    sdxl = SDXLAdapter(load_sdxl(cfg), n)
    snapshot = config_to_dict(cfg)
    for name, seed in jobs:
        st = scenes[name]
        t0 = time.monotonic()
        pic, face = sample_cogenerated(
            sdxl, str(st["face_prompt"]), str(st["face_negative"]), str(st["prompt"]), str(st["negative"]),
            CoGenSpec.from_mapping(st), torch.Generator().manual_seed(seed),
            even_stripes(n, int(st["stripes"]["count"]), float(st["stripes"]["frac"])))
        paths = [save_png(pic.cpu(), out / name / f"s{seed}.png"),
                 save_png(face.cpu(), out / name / f"face_s{seed}.png")]
        dt = time.monotonic() - t0
        append_record(cfg.paths.manifest, RunRecord(ex["stage"], seed, {"run": snapshot, "scene": name},
                                                    [str(p) for p in paths], {}, runtime_s=dt,
                                                    notes="stripes and face generated together; people judge"))
        print(f"{name} s{seed}: {dt:.0f}s", flush=True)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
