"""Download exactly the allow-listed model files (see configs/defaults.yaml: models.*.files).

Usage: python scripts/download_models.py [--exp FILE] [k=v ...] [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import constants

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.models.download import (
    InsufficientDiskError,
    bytes_to_fetch,
    check_disk,
    configured_models,
    fetch,
    plan_downloads,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    add_config_arguments(parser)
    args = parser.parse_args()
    cfg = load_config_from_args(args)

    plan = plan_downloads(cfg.models)
    for p in plan:
        state = "cached" if p.cached else "fetch "
        print(f"  [{state}] {p.size / 1e9:7.3f} GB  {p.repo_id}/{p.path}")
    print(f"total to fetch: {bytes_to_fetch(plan) / 1e9:.3f} GB -> {constants.HF_HUB_CACHE}")

    try:
        needed, free = check_disk(plan, Path(constants.HF_HUB_CACHE), int(cfg.disk.reserve_gb * 1e9))
    except InsufficientDiskError as e:
        print(f"ABORT: {e}", file=sys.stderr)
        return 1
    print(f"disk ok: free {free / 1e9:.2f} GB, after download {(free - needed) / 1e9:.2f} GB")
    if args.dry_run or needed == 0:
        return 0
    for m in configured_models(cfg.models):
        print(f"fetching {m.repo_id}@{m.revision[:10]} ...")
        print(f"  -> {fetch(m)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
