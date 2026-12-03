"""samples.json for the artifact rating page (``web/rating_page``).

Contract
--------
``write_review_samples(path, run_label, items) -> Path`` writes
``{"run": run_label, "items": [{"sample_id", "subject", "composite", "lines"}, ...]}`` in the given
order (the caller shuffles). Image paths are relative to the page. The page validates the file when it
loads (duplicate ids, a run that is not a store path segment) and refuses to start on a bad one.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class RatingItem:
    sample_id: str
    subject: str
    composite: str  # path relative to the page
    lines: str


def write_review_samples(path: Path, run_label: str, items: Sequence[RatingItem]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"run": run_label, "items": [asdict(i) for i in items]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path
