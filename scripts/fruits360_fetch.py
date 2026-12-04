"""Download the listed Fruits-360 class folders and keep an evenly spaced subset as training photos.

  python scripts/fruits360_fetch.py --exp configs/stripes/fruits360.yaml

Uses git (partial, sparse clone at ``dataset.revision``) so only the listed folders are fetched. Writes
<data_dir>/photos/<class>__<file> and <data_dir>/manifest.jsonl (file, class, dataset, url, licence, revision)
for the write-up, then removes the clone. Checks free disk space first. CPU only. Training data only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from omegaconf import OmegaConf

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def spaced(items: list, count: int) -> list:
    """``count`` items evenly spaced over ``items`` (all of them when there are fewer)."""
    if len(items) <= count:
        return list(items)
    return [items[(i * len(items)) // count] for i in range(count)]


def git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True)
    cfg = OmegaConf.to_container(OmegaConf.load(ap.parse_args().exp), resolve=True)["dataset"]
    root = Path(__file__).resolve().parent.parent
    out = root / cfg["data_dir"]
    out.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1e9
    if free_gb < float(cfg["min_free_gb"]):
        raise SystemExit(f"only {free_gb:.2f} GB free, need {cfg['min_free_gb']}")
    clone, photos = out / "clone", out / "photos"
    if clone.exists():
        shutil.rmtree(clone)
    photos.mkdir(exist_ok=True)
    clone.mkdir()
    git("init", "-q", cwd=clone)
    git("remote", "add", "origin", str(cfg["source_url"]), cwd=clone)
    git("config", "core.sparseCheckout", "true", cwd=clone)
    git("sparse-checkout", "init", "--no-cone", cwd=clone)
    git("sparse-checkout", "set", "--no-cone", *[f"/{cfg['split']}/{c}/" for c in cfg["classes"]], cwd=clone)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", str(cfg["revision"]), cwd=clone)
    git("checkout", "-q", "FETCH_HEAD", cwd=clone)
    kept = 0
    with open(out / "manifest.jsonl", "w") as fh:
        for name in cfg["classes"]:
            files = sorted(p for p in (clone / cfg["split"] / name).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            if not files:
                raise SystemExit(f"no photos for class {name!r}")
            for p in spaced(files, int(cfg["per_class"])):
                target = f"{name.replace(' ', '_')}__{p.name}"
                shutil.copy2(p, photos / target)
                fh.write(json.dumps({"file": target, "class": name, "source": str(p.relative_to(clone)),
                                     "dataset": cfg["source_name"], "dataset_url": cfg["source_url"],
                                     "licence": cfg["source_licence"], "revision": cfg["revision"]}) + "\n")
                kept += 1
    shutil.rmtree(clone)
    print(f"done: {kept} photos of {len(cfg['classes'])} classes in {photos}", flush=True)


if __name__ == "__main__":
    main()
