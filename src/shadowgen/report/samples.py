"""Generated drawing samples, read back from the run manifest.

Contract
--------
``sample_id(record) -> str``: stable 12-hex id from the record's identity (stage, run name,
shape, subject, method, seed); independent of display order and of output paths, and opaque so
a rater cannot read the method from it.
``load_samples(manifest, stage, run_names, output_root) -> list[Sample]``: one sample per
identity (the latest record wins if a case was re-run), in manifest order. Image paths are
resolved under ``output_root / run_name`` so they work on any machine that has the outputs.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from shadowgen.manifest import read_records

IDENTITY_KEYS = ("run_name", "shape", "subject", "method")
ID_HEX_CHARS = 12


@dataclass(frozen=True)
class Sample:
    sample_id: str
    run_name: str
    shape: str
    subject: str
    method: str
    seed: int
    run_dir: Path
    lines: Path
    composite: Path
    record: Mapping[str, Any]


def sample_id(record: Mapping[str, Any]) -> str:
    m = record["metrics"]
    key = "|".join([record["stage"], *(str(m[k]) for k in IDENTITY_KEYS), str(record["seed"])])
    return hashlib.sha1(key.encode()).hexdigest()[:ID_HEX_CHARS]


def load_samples(
    manifest: Path, stage: str, run_names: Sequence[str], output_root: Path
) -> list[Sample]:
    by_id: dict[str, Sample] = {}
    for r in read_records(manifest):
        m = r.get("metrics", {})
        if r["stage"] != stage or m.get("run_name") not in run_names:
            continue
        run_dir = output_root / m["run_name"]
        sid = sample_id(r)
        by_id.pop(sid, None)  # re-insert so manifest order reflects the latest record
        by_id[sid] = Sample(
            sample_id=sid, run_name=m["run_name"], shape=m["shape"], subject=m["subject"],
            method=m["method"], seed=int(r["seed"]), run_dir=run_dir,
            lines=run_dir / m["lines_png"], composite=run_dir / m["composite_png"], record=r,
        )
    return list(by_id.values())
