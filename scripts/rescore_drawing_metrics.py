"""Re-score saved spike-1 images with several metric definitions (CPU; no generation).

Usage:
  python scripts/rescore_drawing_metrics.py --exp configs/spikes/drawing_trainfree.yaml device=cpu

For every sample of ``experiment.rescore.runs`` and every text template, writes
  <prefix>.partial.{cos,p,rank}                    lines only
  <prefix>.<variant>.{cos,cos_diff,p,p_diff,rank,rank_gain}   for each full-image variant
where cos = CLIP cosine * 100 with the true subject's text, p = softmax probability of the true
subject among all configured subjects (CLIP logit scale), rank = 1-based rank of the true subject,
*_diff = full - partial and rank_gain = rank(partial) - rank(full).
Outputs under <output_dir>/<rescore.out_subdir>/: ``metric_variants.jsonl`` (one row per image),
``summary_by_method.json``; plus one manifest record per image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import torch

from shadowgen.config import Config, add_config_arguments, load_config_from_args
from shadowgen.drawing import masks
from shadowgen.drawing.settings import known_style
from shadowgen.manifest import RunRecord, append_record
from shadowgen.metrics.clip_score import ClipScorer
from shadowgen.metrics.contrastive import subject_probs, true_rank
from shadowgen.metrics.variants import VARIANTS, full_variants
from shadowgen.report.images import load_png
from shadowgen.report.samples import Sample, load_samples
from shadowgen.report.summary import summarize

ID_KEYS = ("sample_id", "run_name", "shape", "subject", "method", "seed")


def candidate_subjects(ex: Mapping[str, Any]) -> list[str]:
    return list(dict.fromkeys(s for subs in ex["subjects"].values() for s in subs))


def sample_images(s: Sample) -> dict[str, torch.Tensor]:
    """Partial (lines) plus every full variant, rebuilt from the saved PNGs and scene layers."""
    run_ex = s.record["config"]["run"]["experiment"]
    style = known_style(run_ex["known"])
    shadow = load_png(s.run_dir / "scene" / f"{s.shape}_shadow.png", 1).round()
    footprint = load_png(s.run_dir / "scene" / f"{s.shape}_footprint.png", 1).round()
    contour = masks.outline(torch.maximum(shadow, footprint), style.stroke_px)
    lines = load_png(s.lines, 3)
    return {"partial": lines, **full_variants(lines, load_png(s.composite, 3), shadow, contour, style)}


def score_sample(
    scorer: ClipScorer, images: Mapping[str, torch.Tensor], text_emb: Mapping[str, torch.Tensor], true_idx: int
) -> dict[str, float]:
    names = list(images)
    img_emb = scorer.image_embeddings([images[n] for n in names])
    row: dict[str, float] = {}
    idx = torch.full((len(names),), true_idx, dtype=torch.long)
    for prefix, temb in text_emb.items():
        cos = 100.0 * (img_emb @ temb[true_idx])
        probs = subject_probs(img_emb, temb, scorer.logit_scale)
        p = probs[:, true_idx]
        rank = true_rank(probs, idx)
        vals = {n: (float(cos[i]), float(p[i]), int(rank[i])) for i, n in enumerate(names)}
        c0, p0, r0 = vals["partial"]
        row.update({f"{prefix}.partial.cos": c0, f"{prefix}.partial.p": p0, f"{prefix}.partial.rank": r0})
        for v in VARIANTS:
            c, pv, r = vals[v]
            row.update({
                f"{prefix}.{v}.cos": c, f"{prefix}.{v}.cos_diff": c - c0,
                f"{prefix}.{v}.p": pv, f"{prefix}.{v}.p_diff": pv - p0,
                f"{prefix}.{v}.rank": r, f"{prefix}.{v}.rank_gain": r0 - r,
            })
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg: Config = load_config_from_args(parser.parse_args())
    ex, rs = cfg.experiment, cfg.experiment["rescore"]
    torch.set_num_threads(int(rs["cpu_threads"]))
    root = cfg.root / ex["output_dir"]
    out = root / rs["out_subdir"]
    out.mkdir(parents=True, exist_ok=True)

    samples = load_samples(cfg.paths.manifest, ex["stage"], list(rs["runs"]), root)
    subjects = candidate_subjects(ex)
    scorer = ClipScorer(ex["clip"]["model"], ex["clip"]["pretrained"], cfg.device, None)
    text_emb = {
        prefix: scorer.text_embeddings([tpl.format(subject=s) for s in subjects])
        for prefix, tpl in rs["templates"].items()
    }

    rows = []
    for i, s in enumerate(samples):
        metrics = score_sample(scorer, sample_images(s), text_emb, subjects.index(s.subject))
        row = {"sample_id": s.sample_id, "run_name": s.run_name, "shape": s.shape, "subject": s.subject,
               "method": s.method, "seed": s.seed, **metrics}
        rows.append(row)
        append_record(cfg.paths.manifest, RunRecord(
            stage=rs["stage"], seed=s.seed,
            config={"rescore": dict(rs), "clip": dict(ex["clip"]), "subjects": subjects,
                    "source_sample": s.sample_id},
            outputs=[str(s.lines), str(s.composite)], metrics=row,
        ))
        print(f"[{i + 1}/{len(samples)}] {s.run_name} {s.shape} {s.subject} {s.method} s{s.seed}", flush=True)

    with (out / "metric_variants.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    metric_keys = [k for k in rows[0] if k not in ID_KEYS]
    summary = summarize(rows, ["method"], metric_keys)
    (out / "summary_by_method.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metric_variants.jsonl'} ({len(rows)} rows, {len(metric_keys)} metrics)")


if __name__ == "__main__":
    main()
