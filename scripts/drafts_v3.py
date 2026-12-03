"""Arm D step 1: free SDXL-base drafts of single subjects (no shadow conditioning).

Usage (remote, GPU):
  python -m shadowgen.gpu_guard -- python scripts/drafts_v3.py --exp configs/spikes/drawing_v3.yaml --template-check
  python -m shadowgen.gpu_guard -- python scripts/drafts_v3.py --exp configs/spikes/drawing_v3.yaml
--template-check renders every template on ``drafts.template_check``; the default run renders
``drafts.template`` for every subject x seed. Output:
<output_dir>/drafts/<template>/<subject>/s<seed>.png, one manifest record per draft.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record
from shadowgen.report.run_report import slug


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--template-check", action="store_true")
    args = parser.parse_args()
    cfg = load_config_from_args(args)

    import torch

    from shadowgen.drawing.draft import generate_draft
    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.models.registry import load_sdxl
    from shadowgen.report.images import save_png

    d = cfg.experiment["drafts"]
    root = cfg.root / cfg.experiment["output_dir"] / "drafts"
    if args.template_check:
        tc = d["template_check"]
        jobs = [(t, s, seed, "template_check") for t in d["templates"] for s in tc["subjects"] for seed in tc["seeds"]]
    else:
        jobs = [(d["template"], s, seed, "drafts") for s in d["subjects"] for seed in d["seeds"]]
    negative = d["negative"] if args.template_check or not d.get("negative_extra") else f'{d["negative"]}, {d["negative_extra"]}'
    sdxl = SDXLAdapter(load_sdxl(cfg), cfg.models.sdxl.resolution)
    snapshot = config_to_dict(cfg)
    for template, subject, seed, phase in jobs:
        prompt = d["templates"][template].format(subject=subject)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        img = generate_draft(sdxl, prompt, negative, seed, int(d["steps"]), float(d["guidance_scale"]))
        dt = time.perf_counter() - t0
        path = save_png(img, root / phase / template / slug(subject) / f"s{seed}.png")
        append_record(cfg.paths.manifest, RunRecord(
            stage=d["stage"], seed=seed,
            config={"run": snapshot, "case": {"phase": phase, "template": template, "subject": subject,
                                              "prompt": prompt, "negative_prompt": negative}},
            outputs=[str(path)],
            metrics={"phase": phase, "template": template, "subject": subject,
                     "draft_png": str(Path(path).relative_to(root))},
            runtime_s=dt, peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20,
        ))
        print(f"{phase} {template} {subject} s{seed} {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
