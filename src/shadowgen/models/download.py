"""Plan and fetch exactly the allow-listed model files into the local HF cache.

Contract
--------
``plan_downloads(models) -> list[FilePlan]``: every configured file of every model, with its
remote size and whether it is already cached at the pinned revision. Fails if a configured file
does not exist in the repo (typo guard) or a repo is not allow-listed.
``check_disk(plan, target_dir, reserve_bytes)``: raises ``InsufficientDiskError`` if fetching the
missing files would leave less than ``reserve_bytes`` free.
``fetch(model)``: ``snapshot_download`` restricted to ``model.files`` at ``model.revision``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from shadowgen.config import ModelConfig, ModelsConfig
from shadowgen.models.allowlist import ensure_allowed


class InsufficientDiskError(RuntimeError):
    pass


@dataclass(frozen=True)
class FilePlan:
    repo_id: str
    path: str
    size: int
    cached: bool


def configured_models(models: ModelsConfig) -> list[ModelConfig]:
    return [models.sdxl, models.sd2]


def plan_downloads(models: ModelsConfig, api: Optional[object] = None) -> list[FilePlan]:
    from huggingface_hub import HfApi, try_to_load_from_cache

    api = api or HfApi()
    plan: list[FilePlan] = []
    for m in configured_models(models):
        ensure_allowed(m, models)
        infos = {i.path: i for i in api.get_paths_info(m.repo_id, list(m.files), revision=m.revision)}
        missing = [f for f in m.files if f not in infos]
        if missing:
            raise FileNotFoundError(f"{m.repo_id}@{m.revision}: files not in repo: {missing}")
        for f in m.files:
            cached = isinstance(try_to_load_from_cache(m.repo_id, f, revision=m.revision), str)
            plan.append(FilePlan(m.repo_id, f, int(getattr(infos[f], "size", 0) or 0), cached))
    return plan


def bytes_to_fetch(plan: list[FilePlan]) -> int:
    return sum(p.size for p in plan if not p.cached)


def check_disk(plan: list[FilePlan], target_dir: Path, reserve_bytes: int) -> tuple[int, int]:
    """Return (needed, free) bytes; raise if free - needed < reserve."""
    target_dir.mkdir(parents=True, exist_ok=True)
    needed = bytes_to_fetch(plan)
    free = shutil.disk_usage(target_dir).free
    if free - needed < reserve_bytes:
        raise InsufficientDiskError(
            f"need {needed / 1e9:.2f} GB, free {free / 1e9:.2f} GB, reserve {reserve_bytes / 1e9:.2f} GB"
        )
    return needed, free


def fetch(m: ModelConfig) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(m.repo_id, revision=m.revision, allow_patterns=list(m.files))
