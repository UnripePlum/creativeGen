"""Train a one-caption LoRA on SDXL base from the images listed in a data folder (first use: the ROK Army
uniform LoRA; also the bar-portrait LoRA, configs/stripes/barface_lora.yaml).

  python -m shadowgen.gpu_guard -- python scripts/rok_lora_train.py --exp configs/soldier/rok_lora.yaml

Reads <data_dir>/raw/<file> for every file listed in <data_dir>/keep.txt (one file name per line; the
licence of each is in <data_dir>/manifest.jsonl). Writes adapters to <outputs>/<output_subdir>/lora_<step>.pt
and a manifest record.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record


DEFAULT_NOTES = "team-trained LoRA on freely licensed Commons photos (see data manifest)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    root = Path(__file__).resolve().parent.parent
    data = root / ex["data_dir"]
    names = [l.strip() for l in (data / "keep.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    images = [Image.open(data / "raw" / n).convert("RGB") for n in names]
    out = cfg.paths.outputs / ex["output_subdir"]
    out.mkdir(parents=True, exist_ok=True)

    from shadowgen.drawing.sdxl import SDXLAdapter
    from shadowgen.models.registry import load_sdxl
    from shadowgen.soldier.lora_train import LoraTrainSpec, train_lora

    sdxl = SDXLAdapter(load_sdxl(cfg), int(cfg.models.sdxl.resolution))
    spec = LoraTrainSpec.from_mapping(ex["lora"])
    t0 = time.monotonic()
    log = open(out / "train_log.txt", "a")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    def save(step: int, state: dict) -> None:
        p = out / f"lora_{step}.pt"
        torch.save(state, p)
        say(f"saved {p}")

    say(f"{len(images)} images, caption: {ex['caption']}")
    train_lora(sdxl, images, str(ex["caption"]), spec, torch.Generator().manual_seed(int(cfg.seed)), say, save)
    append_record(cfg.paths.manifest, RunRecord(
        ex["stage"], int(cfg.seed), {"run": config_to_dict(cfg), "images": names},
        [str(out / f"lora_{spec.steps}.pt")], {}, runtime_s=time.monotonic() - t0,
        notes=str(ex.get("notes", DEFAULT_NOTES))))


if __name__ == "__main__":
    main()
