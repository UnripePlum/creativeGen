"""Aggregate per-image metric rows into mean / std / min / max tables.

Contract
--------
``summarize(rows, group_keys, metric_keys) -> list[dict]``: one entry per distinct value tuple
of ``group_keys`` (sorted), with ``n`` and, per metric, ``mean``, ``std`` (population),
``min`` and ``max``. ``rows`` are flat mappings holding both group and metric keys.
"""
from __future__ import annotations

import statistics
from typing import Any, Mapping, Sequence


def _stats(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def summarize(
    rows: Sequence[Mapping[str, Any]], group_keys: Sequence[str], metric_keys: Sequence[str]
) -> list[dict[str, Any]]:
    groups: dict[tuple, list[Mapping[str, Any]]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in group_keys), []).append(r)
    out = []
    for key in sorted(groups):
        members = groups[key]
        entry: dict[str, Any] = dict(zip(group_keys, key))
        entry["n"] = len(members)
        for m in metric_keys:
            entry[m] = _stats([float(r[m]) for r in members])
        out.append(entry)
    return out
