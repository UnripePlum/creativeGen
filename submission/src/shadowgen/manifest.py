"""Append-only JSONL run manifest.

Contract
--------
``append_record(path, record)`` appends one JSON line. Each append is one ``write`` on an
``O_APPEND`` descriptor under an exclusive ``flock``, so concurrent processes never interleave
or lose lines. Existing lines are never rewritten. ``read_records(path)`` returns all records.
The course rules require reporting sample counts, seeds and how results were selected;
every run that produces reportable output appends a record.
"""

from __future__ import annotations

import fcntl
import json
import os
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


@dataclass(frozen=True)
class RunRecord:
    stage: str
    seed: int
    config: Mapping[str, Any]  # snapshot, e.g. shadowgen.config.config_to_dict(cfg)
    outputs: Sequence[str]
    metrics: Mapping[str, Any] = field(default_factory=dict)
    runtime_s: Optional[float] = None
    peak_vram_mib: Optional[float] = None
    notes: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def append_record(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _jsonable({f.name: getattr(record, f.name) for f in fields(record)})
    line = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            written = os.write(fd, line)
            if written != len(line):
                raise OSError(f"short write to manifest {path}: {written}/{len(line)} bytes")
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value
