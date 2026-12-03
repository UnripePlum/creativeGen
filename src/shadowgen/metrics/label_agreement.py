"""Join exported human labels with per-image metric rows and rank the metric variants.

Contract
--------
``load_label_files(paths) -> dict[sample_id, float]``: mean rating per sample over raters. Each
file is the review page export ``{run, rater, timestamp, labels: [{sample_id, rating}]}``;
ratings must be 0, 1 or 2. If one rater appears in several files, their later file wins.
``variant_agreement(rows, ratings, metric_keys, top_k, positive_min, negative_max)`` -> one entry
per metric with ``spearman`` (score vs mean rating, all rated samples), ``auc`` (mean rating >=
``positive_min`` versus <= ``negative_max``), ``top_k_rated_2`` (positives among the ``top_k``
highest-scored rated samples), ``n``, ``n_pos``, ``n_neg``; sorted by AUC, highest first, nan last.
Rank-type metrics (key ending in ``.rank``; lower is better) are negated so higher = better.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from shadowgen.metrics.agreement import auc, spearman, top_k_hits

VALID_RATINGS = (0, 1, 2)
LOWER_IS_BETTER_SUFFIX = ".rank"


def load_label_files(paths: Sequence[Path]) -> dict[str, float]:
    per_rater: dict[str, dict[str, int]] = {}
    for p in paths:
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        rater = str(doc["rater"])
        for lab in doc["labels"]:
            r = int(lab["rating"])
            if r not in VALID_RATINGS:
                raise ValueError(f"{p}: invalid rating {r} for {lab['sample_id']}")
            per_rater.setdefault(rater, {})[str(lab["sample_id"])] = r
    sums: dict[str, list[int]] = {}
    for labels in per_rater.values():
        for sid, r in labels.items():
            sums.setdefault(sid, []).append(r)
    return {sid: sum(v) / len(v) for sid, v in sums.items()}


def oriented(key: str, value: float) -> float:
    return -value if key.endswith(LOWER_IS_BETTER_SUFFIX) else value


def variant_agreement(
    rows: Sequence[Mapping[str, Any]],
    ratings: Mapping[str, float],
    metric_keys: Sequence[str],
    top_k: int,
    positive_min: float,
    negative_max: float,
) -> list[dict[str, Any]]:
    rated = [r for r in rows if r["sample_id"] in ratings]
    y = [ratings[r["sample_id"]] for r in rated]
    pos_mask = [v >= positive_min for v in y]
    binary = [(i, v >= positive_min) for i, v in enumerate(y) if v >= positive_min or v <= negative_max]
    out = []
    for key in metric_keys:
        s = [oriented(key, float(r[key])) for r in rated]
        out.append({
            "metric": key,
            "spearman": spearman(s, y) if len(s) > 1 else math.nan,
            "auc": auc([s[i] for i, _ in binary], [p for _, p in binary]),
            f"top_{top_k}_rated_2": top_k_hits(s, pos_mask, top_k),
            "n": len(s),
            "n_pos": sum(p for _, p in binary),
            "n_neg": sum(not p for _, p in binary),
        })
    return sorted(out, key=lambda e: (math.isnan(e["auc"]), -e["auc"] if not math.isnan(e["auc"]) else 0))
