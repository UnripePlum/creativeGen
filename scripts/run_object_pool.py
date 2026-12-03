"""Build a pool of stage-1 objects: train, shadow family, corner view, then two overview sheets.

Usage (run as a plain process; each GPU step wraps itself in shadowgen.gpu_guard, so other
jobs can use the GPU between steps):
    python scripts/run_object_pool.py --exp configs/spikes/object_pool.yaml

For every object in ``experiment.objects`` the steps are
  train   scripts/spike_object.py with the training config + the object's prompt and profile
  family  scripts/render_shadow_family.py into <object>/shadow_family
  corner  scripts/render_scene_layers.py (corner-view preset) into <object>/corner_view
each skipped when its output exists (resumable) and retried up to ``max_attempts``; an object
whose step keeps failing is dropped. Finally ``_sheets/`` gets the corner views of all objects
(one more render_scene_layers call) and their turntables stacked, and ``pool_status.json``
records every step.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record


@dataclass(frozen=True)
class Step:
    name: str
    done: Path              # exists once the step has succeeded
    argv: tuple[str, ...]   # script and its arguments (run with the current interpreter under gpu_guard)


def dotted(prefix: str, overrides: Mapping[str, Any]) -> list[str]:
    """{"a.b": [1, 2]} -> ["<prefix>a.b=[1, 2]"]; values JSON-encoded so YAML parsing keeps their types."""
    return [f"{prefix}{k}={json.dumps(config_to_dict(v))}" for k, v in overrides.items()]


def object_steps(cfg, obj: Mapping[str, Any]) -> list[Step]:
    ex = cfg.experiment
    root_rel = Path(cfg.paths.outputs.relative_to(cfg.root)) / ex["output_subdir"]
    run_rel = root_rel / obj["name"]
    run_abs = cfg.root / run_rel
    profile = ex["profiles"][obj["profile"]]
    prompt = ex["prompt_template"].format(subject=obj["subject"])
    train = ("scripts/spike_object.py", "--exp", ex["train_config"],
             f"experiment.output_subdir={ex['output_subdir']}", f"experiment.run_name={obj['name']}",
             f"experiment.object.prompt={json.dumps(prompt)}", f"experiment.object.subject={json.dumps(obj['subject'])}",
             *dotted("experiment.", profile["train"]))
    family = ("scripts/render_shadow_family.py", "--exp", ex["family_config"],
              f"experiment.source_run={run_rel}", *dotted("experiment.", profile["family"]))
    corner = ("scripts/render_scene_layers.py", "--exp", ex["view_config"],
              f"experiment.sources={json.dumps([str(run_rel)])}",
              f"experiment.output_subdir={Path(ex['output_subdir']) / obj['name'] / 'corner_view'}",
              "experiment.sheet_name=corner.png")
    return [
        Step("train", run_abs / "checkpoint.pt", train),
        Step("family", run_abs / "shadow_family" / "family.json", family),
        Step("corner", run_abs / "corner_view" / "corner.png", corner),
    ]


def run_step(step: Step, max_attempts: int, log) -> dict[str, Any]:
    if step.done.exists():
        return {"status": "skipped (exists)", "attempts": 0}
    for attempt in range(1, max_attempts + 1):
        t0 = time.monotonic()
        cmd = [sys.executable, "-m", "shadowgen.gpu_guard", "--", sys.executable, *step.argv]
        log(f"[pool] {step.name} attempt {attempt}: {' '.join(step.argv[:1])} ...")
        code = subprocess.run(cmd).returncode
        if code == 0 and step.done.exists():
            return {"status": "ok", "attempts": attempt, "minutes": round((time.monotonic() - t0) / 60, 2)}
        log(f"[pool] {step.name} failed (exit {code})")
    return {"status": "failed", "attempts": max_attempts}


def turntable_sheet(objects: Sequence[tuple[str, Path]], width: int, path: Path) -> Path:
    rows = []
    for name, png in objects:
        im = Image.open(png).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        ImageDraw.Draw(im).text((6, 6), name, fill=(0, 0, 0))
        rows.append(im)
    sheet = Image.new("RGB", (width, sum(r.height for r in rows) + 2 * (len(rows) - 1)), (128, 128, 128))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 2
    sheet.save(path)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args(argv))
    ex = cfg.experiment
    log = lambda m: print(m, flush=True)  # noqa: E731
    root = cfg.paths.outputs / ex["output_subdir"]
    root.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {}
    for obj in ex["objects"]:
        status[obj["name"]] = {"subject": obj["subject"], "profile": obj["profile"]}
        for step in object_steps(cfg, obj):
            result = run_step(step, int(ex["max_attempts"]), log)
            status[obj["name"]][step.name] = result
            if result["status"] == "failed":
                log(f"[pool] dropping {obj['name']}")
                break
        (root / "pool_status.json").write_text(json.dumps(status, indent=1))

    done = [o for o in ex["objects"] if (root / o["name"] / "corner_view" / "corner.png").exists()]
    sheets = root / ex["sheets"]["dirname"]
    sheets.mkdir(parents=True, exist_ok=True)
    outputs = []
    if done:
        rel = Path(cfg.paths.outputs.relative_to(cfg.root)) / ex["output_subdir"]
        made = sheets / "corner_layers" / ex["sheets"]["corner_name"]
        made.unlink(missing_ok=True)  # always rebuilt so it covers every finished object
        corner = Step("sheet", made, (
            "scripts/render_scene_layers.py", "--exp", ex["view_config"],
            f"experiment.sources={json.dumps([str(rel / o['name']) for o in done])}",
            f"experiment.output_subdir={Path(ex['output_subdir']) / ex['sheets']['dirname'] / 'corner_layers'}",
            f"experiment.sheet_name={ex['sheets']['corner_name']}"))
        status["_sheet"] = run_step(corner, 1, log)
        if made.exists():
            outputs.append(str(made))
        outputs.append(str(turntable_sheet([(o["name"], root / o["name"] / "turntable.png") for o in done],
                                           int(ex["sheets"]["turntable_width"]), sheets / ex["sheets"]["turntable_name"])))
    (root / "pool_status.json").write_text(json.dumps(status, indent=1))
    append_record(cfg.paths.manifest, RunRecord(stage=ex["stage"], seed=cfg.seed, config=config_to_dict(cfg),
                                                outputs=[str(root / "pool_status.json"), *outputs],
                                                metrics={"objects_done": [o["name"] for o in done]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
