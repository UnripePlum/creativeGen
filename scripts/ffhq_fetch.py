"""Download one shard of the FFHQ 256 px copy and keep its first photos as training photos.

  python scripts/ffhq_fetch.py --exp configs/stripes/ffhq.yaml

Contract: reads ``dataset`` of the config (mirror_repo, mirror_revision, mirror_file, data_dir, photos_subdir,
count, min_free_gb, source_*). Writes <data_dir>/<photos_subdir>/<file> for the first ``count`` photos of the
shard by file name, unchanged, and <data_dir>/photos_manifest.jsonl (file, dataset, url, licence, mirror,
revision) for the write-up, then removes the downloaded archive. Checks free disk space first. CPU only.
Training data only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
DOWNLOAD_SUBDIR = "download"
MANIFEST_NAME = "photos_manifest.jsonl"


def first_photos(names: list[str], count: int) -> list[str]:
    """The first ``count`` image members of an archive listing, ordered by file name."""
    photos = sorted((n for n in names if n.lower().endswith(IMAGE_SUFFIXES)), key=lambda n: Path(n).name)
    return photos[:count]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exp", type=Path, required=True)
    cfg = OmegaConf.to_container(OmegaConf.load(ap.parse_args().exp), resolve=True)["dataset"]
    root = Path(__file__).resolve().parent.parent
    out = root / cfg["data_dir"]
    photos, download = out / cfg["photos_subdir"], out / DOWNLOAD_SUBDIR
    photos.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out).free / 1e9
    if free_gb < float(cfg["min_free_gb"]):
        raise SystemExit(f"only {free_gb:.2f} GB free, need {cfg['min_free_gb']}")
    archive = hf_hub_download(str(cfg["mirror_repo"]), str(cfg["mirror_file"]), repo_type="dataset",
                              revision=str(cfg["mirror_revision"]), local_dir=download)
    with zipfile.ZipFile(archive) as zf, open(out / MANIFEST_NAME, "w") as fh:
        members = first_photos(zf.namelist(), int(cfg["count"]))
        if len(members) < int(cfg["count"]):
            raise SystemExit(f"the shard has {len(members)} photos, need {cfg['count']}")
        for member in members:
            name = Path(member).name
            (photos / name).write_bytes(zf.read(member))
            fh.write(json.dumps({"file": name, "source": member, "dataset": cfg["source_name"],
                                 "dataset_url": cfg["source_url"], "licence": cfg["source_licence"],
                                 "mirror": cfg["mirror_repo"], "revision": cfg["mirror_revision"]}) + "\n")
    shutil.rmtree(download)
    print(f"done: {len(members)} photos in {photos}", flush=True)


if __name__ == "__main__":
    main()
