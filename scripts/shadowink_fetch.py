"""Download the configured Quick, Draw! categories (bounded, resumable).

Usage: python scripts/shadowink_fetch.py --exp configs/shadowink/base.yaml
"""
from __future__ import annotations

import argparse

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.shadowink.quickdraw import QuickDrawSpec, fetch_category


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    spec = QuickDrawSpec.from_mapping(ex["quickdraw"])
    directory = cfg.root / ex["data_dir"]
    reserve = int(cfg.disk.reserve_gb * 1e9)
    for category in ex["quickdraw"]["categories"]:
        path = fetch_category(spec, category, directory, reserve)
        print(f"{category}: {path.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
