"""Build the report of one spike run from its per-image rows.

Contract
--------
``build_run_report(out_dir, rows, methods, seeds, metric_keys, thumb_px, title)``. Each row
holds ``shape``, ``subject``, ``method``, ``seed``, ``lines_png`` and ``composite_png`` (paths relative to
``out_dir``) and the metric keys. Writes, under ``out_dir``: ``sheets/<shape>__<subject>__{composite,
lines}.png`` (rows = methods, columns = seeds), ``summary.json`` and ``index.html``.
Returns the index path.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from shadowgen.report.html import write_index
from shadowgen.report.sheets import contact_sheet
from shadowgen.report.summary import summarize

VIEWS = ("composite", "lines")  # row key of view v is f"{v}_png"
GROUPINGS: Mapping[str, Sequence[str]] = {
    "per method": ("method",),
    "per shape": ("shape",),
    "per method x shape": ("method", "shape"),
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def build_run_report(
    out_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    methods: Sequence[str],
    seeds: Sequence[int],
    metric_keys: Sequence[str],
    thumb_px: int,
    title: str,
) -> Path:
    cases = sorted({(r["shape"], r["subject"]) for r in rows})
    index = {(r["shape"], r["subject"], r["method"], r["seed"]): r for r in rows}
    sheets: list[tuple[str, str]] = []
    for shape, subject in cases:
        for view in VIEWS:
            grid = [
                [
                    (out_dir / index[(shape, subject, m, s)][f"{view}_png"]) if (shape, subject, m, s) in index else None
                    for s in seeds
                ]
                for m in methods
            ]
            rel = Path("sheets") / f"{slug(shape)}__{slug(subject)}__{view}.png"
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            contact_sheet(
                grid, list(methods), [f"seed {s}" for s in seeds], f"{shape} / {subject} / {view}", thumb_px
            ).save(out_dir / rel)
            sheets.append((f"{shape} / {subject} / {view}", rel.as_posix()))

    tables = {name: summarize(rows, keys, metric_keys) for name, keys in GROUPINGS.items()}
    (out_dir / "summary.json").write_text(
        json.dumps({"n_images": len(rows), "metrics": list(metric_keys), "tables": tables}, indent=2),
        encoding="utf-8",
    )
    index_path = out_dir / "index.html"
    write_index(index_path, title, tables, sheets)
    return index_path
