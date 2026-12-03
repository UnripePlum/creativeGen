"""Smoke test: load SDXL and SD2 through the registry from the local cache, report VRAM, free.

Run through the GPU guard:  python -m shadowgen.gpu_guard -- python scripts/check_models.py [k=v ...]
"""

from __future__ import annotations

import argparse
import gc

import torch

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.models.registry import load_sd2, load_sdxl


def _vram(tag: str) -> None:
    alloc = torch.cuda.memory_allocated() / 2**20
    free, _ = torch.cuda.mem_get_info()
    print(f"{tag:28s} allocated {alloc:8.0f} MiB  device free {free / 2**20:8.0f} MiB")


def _describe(bundle) -> None:
    for name in ("unet", "vae", "text_encoder", "text_encoder_2"):
        m = getattr(bundle, name, None)
        if m is not None:
            p = next(m.parameters())
            print(f"  {name:15s} {type(m).__name__:30s} {p.dtype} {p.device}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())

    _vram("start")
    for name, loader in (("sdxl", load_sdxl), ("sd2", load_sd2)):
        bundle = loader(cfg)
        _describe(bundle)
        _vram(f"after load_{name}")
        del bundle
        gc.collect()
        torch.cuda.empty_cache()
        _vram(f"after freeing {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
