"""List (and with --download, fetch) freely licensed Commons photos of ROK Army soldiers for the uniform LoRA.

  python scripts/rok_dataset.py --exp configs/soldier/rok_dataset.yaml            # list candidates only
  python scripts/rok_dataset.py --exp configs/soldier/rok_dataset.yaml --download # fetch thumbnails

Writes <data_dir>/candidates.jsonl (every file seen, with licence and the reason it was kept or dropped) and,
with --download, <data_dir>/raw/<n>.jpg plus <data_dir>/manifest.jsonl (url, page, licence, author, date)
for the write-up. Which downloaded photos are used for training is decided by people in <data_dir>/keep.txt.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf

from shadowgen.data.commons import CommonsClient, allowed, walk_category, year


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    cfg = OmegaConf.to_container(OmegaConf.load(a.exp), resolve=True)["dataset"]
    root = Path(__file__).resolve().parent.parent
    out = root / cfg["data_dir"]
    out.mkdir(parents=True, exist_ok=True)
    client = CommonsClient(cfg["user_agent"], int(cfg["thumb_px"]), float(cfg["pause_s"]))

    files = {}
    for cat in cfg["categories"]:
        for f in walk_category(cat, int(cfg["depth"]), cfg["exclude_categories"], client):
            files[f.title] = f
    kept = []
    with open(out / "candidates.jsonl", "w") as fh:
        for f in sorted(files.values(), key=lambda f: f.title):
            y = year(f)
            why = ("licence" if not allowed(f, cfg["licenses"]) else
                   "year" if y is None or y < int(cfg["min_year"]) else
                   "size" if min(f.width, f.height) < int(cfg["min_side_px"]) else "kept")
            fh.write(json.dumps({**asdict(f), "year": y, "status": why}, ensure_ascii=False) + "\n")
            if why == "kept":
                kept.append(f)
    print(f"{len(files)} files, {len(kept)} kept -> {out / 'candidates.jsonl'}")

    if a.download:
        (out / "raw").mkdir(exist_ok=True)
        with open(out / "manifest.jsonl", "w") as fh:
            for i, f in enumerate(kept[: int(cfg["max_files"])]):
                p = out / "raw" / f"{i:04d}.jpg"
                if not p.exists():
                    p.write_bytes(client.fetch(f.url))
                fh.write(json.dumps({"file": p.name, **asdict(f)}, ensure_ascii=False) + "\n")
        print(f"downloaded {min(len(kept), int(cfg['max_files']))} -> {out / 'raw'}")


if __name__ == "__main__":
    main()
