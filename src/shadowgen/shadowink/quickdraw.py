"""Quick, Draw! sketches (Google, CC BY 4.0): bounded download and reading.

Contract
--------
``fetch_category(spec, category, directory, reserve_bytes) -> Path``
    Streams ``{spec.url_base}/{category}.ndjson`` and keeps the first ``spec.per_category``
    sketches the game recognised, then stops reading. Writes ``directory/<category>.ndjson``
    atomically, one JSON list of strokes ``[[xs], [ys]]`` per line. Skips an existing file.
    Raises ``InsufficientDiskError`` when fewer than ``reserve_bytes + spec.max_bytes`` are free.
``read_category(directory, category) -> list[list[np.ndarray]]``
    Sketches as lists of (N, 2) int16 strokes.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np

from shadowgen.models.download import InsufficientDiskError


@dataclass(frozen=True)
class QuickDrawSpec:
    url_base: str
    per_category: int
    max_bytes: int            # upper bound of one stored category file
    timeout_s: float
    user_agent: str

    @staticmethod
    def from_mapping(m: Mapping) -> "QuickDrawSpec":
        return QuickDrawSpec(
            url_base=str(m["url_base"]).rstrip("/"),
            per_category=int(m["per_category"]),
            max_bytes=int(m["max_bytes"]),
            timeout_s=float(m["timeout_s"]),
            user_agent=str(m["user_agent"]),
        )


def category_path(directory: Path, category: str) -> Path:
    return directory / f"{category.replace(' ', '_')}.ndjson"


def fetch_category(spec: QuickDrawSpec, category: str, directory: Path, reserve_bytes: int) -> Path:
    path = category_path(directory, category)
    if path.exists():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free - spec.max_bytes < reserve_bytes:
        raise InsufficientDiskError(
            f"{category}: free {free / 1e9:.2f} GB, need {spec.max_bytes / 1e9:.2f} GB "
            f"above a reserve of {reserve_bytes / 1e9:.2f} GB"
        )
    url = f"{spec.url_base}/{urllib.parse.quote(category)}.ndjson"
    request = urllib.request.Request(url, headers={"User-Agent": spec.user_agent})
    kept = written = 0
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".part")
    try:
        with os.fdopen(fd, "w") as out, urllib.request.urlopen(request, timeout=spec.timeout_s) as response:
            for raw in response:
                record = json.loads(raw)
                if not record.get("recognized"):
                    continue
                line = json.dumps(record["drawing"], separators=(",", ":")) + "\n"
                written += len(line)
                if written > spec.max_bytes:
                    break
                out.write(line)
                kept += 1
                if kept >= spec.per_category:
                    break
        if kept == 0:
            raise RuntimeError(f"{category}: no recognised sketch at {url}")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def read_category(directory: Path, category: str) -> list[list[np.ndarray]]:
    sketches = []
    with open(category_path(directory, category)) as handle:
        for line in handle:
            sketches.append([np.asarray(stroke, np.int16).T for stroke in json.loads(line)])
    return sketches
