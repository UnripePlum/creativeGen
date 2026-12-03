"""Leaderboard of sampled drawings by CLIP (non-generative; scoring only, per the course rules).

The leaderboard orders candidates for people to look at. It selects nothing: every sampled
image stays on disk and in the leaderboard file, and the team picks what is shown.

Contract
--------
``collect(records, stage, sample_dir) -> list[Candidate]``
    One candidate per scene x subject x seed from the manifest records of ``stage`` whose
    outputs lie under ``sample_dir``. A scene x subject sampled twice keeps its latest record.
``score(scorer, candidates, subjects, template, load) -> list[dict]``
    One row per candidate, in the input order. ``load(candidate)`` returns the images keyed by
    ``KINDS``: ``composite`` (ink + shadow + object), ``shadow`` (ink + shadow, no object, so an
    object that is itself the subject cannot earn the score) and ``lines`` (the ink alone):
      ``*_cos``  CLIP cosine * 100 with the candidate's own subject;
      ``*_p``    softmax probability of that subject among ``subjects`` (CLIP logit scale);
      ``*_rank`` its 1-based rank among ``subjects``;
      ``need_p = shadow_p - lines_p``  how much the shadow adds (positive: the lines alone
      read less like the subject than lines and shadow together).
``keep(row, limits) -> bool``
    The screening rule: ink coverage of the bare paper within ``[min_ink_share, max_ink_share]``.
``order(rows, key) -> list[dict]``   descending by ``key``; ties broken by scene, subject, seed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import torch

from shadowgen.metrics.contrastive import subject_probs, true_rank

KINDS = ("composite", "shadow", "lines")


class Embedder(Protocol):
    logit_scale: float

    def image_embeddings(self, images: Sequence[torch.Tensor]) -> torch.Tensor: ...
    def text_embeddings(self, texts: Sequence[str]) -> torch.Tensor: ...


@dataclass(frozen=True)
class Candidate:
    scene: str
    subject: str
    seed: int
    lines: Path
    composite: Path
    ink_share: float
    ink_on_shadow: float
    layers: str                 # the scene's layer directory, as recorded by the sampling run


def subject_dir(sample_dir: Path, scene: str, subject: str) -> Path:
    """Where ``render.draw_scene`` output for one scene x subject lives."""
    return sample_dir / scene / subject.replace(" ", "_")


def collect(records: Sequence[Mapping[str, Any]], stage: str, sample_dir: Path) -> list[Candidate]:
    latest: dict[tuple[str, str], Mapping[str, Any]] = {}
    for record in records:
        if record["stage"] != stage or not record["outputs"]:
            continue
        metrics = record["metrics"]
        folder = subject_dir(sample_dir, metrics["object"], metrics["subject"])
        if Path(record["outputs"][0]).parent == folder:
            latest[(metrics["object"], metrics["subject"])] = metrics
    candidates = []
    for (scene, subject), metrics in latest.items():
        folder = subject_dir(sample_dir, scene, subject)
        for sample in metrics["samples"]:
            seed = int(sample["seed"])
            candidates.append(Candidate(
                scene=scene, subject=subject, seed=seed,
                lines=folder / f"s{seed}_lines.png", composite=folder / f"s{seed}_composite.png",
                ink_share=float(sample["ink_share"]), ink_on_shadow=float(sample["ink_on_shadow"]),
                layers=str(metrics["layers"]),
            ))
    return candidates


def score(scorer: Embedder, candidates: Sequence[Candidate], subjects: Sequence[str], template: str,
          load: Callable[[Candidate], Mapping[str, torch.Tensor]]) -> list[dict[str, Any]]:
    text = scorer.text_embeddings([template.format(subject=s) for s in subjects])
    rows = []
    for c in candidates:
        true = subjects.index(c.subject)
        images = load(c)
        emb = scorer.image_embeddings([images[kind] for kind in KINDS])
        probs = subject_probs(emb, text, scorer.logit_scale)
        ranks = true_rank(probs, torch.full((len(KINDS),), true, dtype=torch.long, device=probs.device))
        row: dict[str, Any] = {"scene": c.scene, "subject": c.subject, "seed": c.seed,
                               "composite": str(c.composite), "lines": str(c.lines),
                               "ink_share": c.ink_share, "ink_on_shadow": c.ink_on_shadow}
        for i, kind in enumerate(KINDS):
            row[f"{kind}_cos"] = float(100.0 * emb[i] @ text[true])
            row[f"{kind}_p"] = float(probs[i, true])
            row[f"{kind}_rank"] = int(ranks[i])
        row["need_p"] = row["shadow_p"] - row["lines_p"]
        rows.append(row)
    return rows


def keep(row: Mapping[str, Any], limits: Mapping[str, Any]) -> bool:
    return float(limits["min_ink_share"]) <= row["ink_share"] <= float(limits["max_ink_share"])


def order(rows: Sequence[Mapping[str, Any]], key: str) -> list[Mapping[str, Any]]:
    return sorted(rows, key=lambda r: (-r[key], r["scene"], r["subject"], r["seed"]))
