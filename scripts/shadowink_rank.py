"""Order one sampling run by CLIP so people can look at the most promising drawings first.

Usage (same --exp and overrides as the shadowink_sample.py run being ordered):
  python -m shadowgen.gpu_guard -- python scripts/shadowink_rank.py --exp configs/shadowink/base.yaml

Writes into the run's sample folder:
  leaderboard.jsonl   every sampled image with its scores and whether it passed screening
  top_<sort_by>.png, top_<sort_by>.tsv   the first ``rank.top`` screened images by ``rank.sort_by`` (at most
                      ``rank.per_subject`` per scene x subject), reading order = rank
and one manifest record with the counts. Nothing is selected here: the sheet is a viewing
order, every image stays on disk, and the team picks what is shown.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record, read_records
from shadowgen.metrics.clip_score import ClipScorer
from shadowgen.report.images import load_png
from shadowgen.report.sheets import contact_sheet
from shadowgen.shadowink import cond_unet, diffusion, ink, rank
from shadowgen.shadowink.render import load_scene, sample_dir_name

TOP_COLUMNS = ("rank", "scene", "subject", "seed")


def top_rows(ordered: list, limit: int, per_subject: int) -> list:
    seen: Counter = Counter()
    top = []
    for row in ordered:
        key = (row["scene"], row["subject"])
        if seen[key] < per_subject:
            seen[key] += 1
            top.append(row)
        if len(top) == limit:
            break
    return top


def image_loader(root: Path, device: str, shadow_gray: float):
    """candidate -> the images ``rank.score`` compares; each scene's layers are read once per run."""
    scenes: dict = {}

    def load(c: rank.Candidate) -> dict:
        if c.layers not in scenes:
            scenes[c.layers] = load_scene(root / c.layers, "cpu").shadow
        lines = load_png(c.lines, 3)
        return {"composite": load_png(c.composite, 3), "lines": lines,
                "shadow": ink.shadowed(lines, scenes[c.layers], shadow_gray)}

    return load


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, sm, rk = cfg.experiment, cfg.experiment["sample"], cfg.experiment["rank"]
    torch.set_num_threads(int(ex["cpu_threads"]))
    out = cfg.root / ex["output_dir"] / ex["run_name"]
    checkpoint = (cond_unet.latest_checkpoint(out / "checkpoints") if sm["checkpoint"] == "latest"
                  else cfg.root / Path(str(sm["checkpoint"])))
    sample_dir = out / "samples" / sample_dir_name(
        checkpoint, diffusion.SampleSpec.from_mapping(sm), bool(sm["all_subjects"]), str(sm["label"]))

    candidates = rank.collect(read_records(cfg.paths.manifest), f"{ex['stage']}_sample", sample_dir)
    if not candidates:
        raise SystemExit(f"no sampled images recorded for {sample_dir}")
    scorer = ClipScorer(rk["clip"]["model"], rk["clip"]["pretrained"], cfg.device, None)
    subjects = [str(s) for s in ex["quickdraw"]["categories"]]
    rows = rank.score(scorer, candidates, subjects, str(rk["template"]),
                      image_loader(cfg.root, cfg.device, float(ex["pairs"]["shadow_gray"])))
    for row in rows:
        row["screened_in"] = rank.keep(row, rk)

    sort_by = str(rk["sort_by"])
    ordered = rank.order(rows, sort_by)
    with (sample_dir / "leaderboard.jsonl").open("w", encoding="utf-8") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    top = top_rows([r for r in ordered if r["screened_in"]], int(rk["top"]), int(rk["per_subject"]))
    columns = int(rk["columns"])
    grid = [[Path(r["composite"]) for r in top[i:i + columns]] for i in range(0, len(top), columns)]
    grid = [row + [None] * (columns - len(row)) for row in grid]
    labels = [f"rank {i * columns + 1}-{i * columns + len([c for c in row if c])}" for i, row in enumerate(grid)]
    contact_sheet(grid, labels, [str(c + 1) for c in range(columns)],
                  f"{ex['run_name']} {sample_dir.name}: viewing order by {sort_by}",
                  int(rk["thumb_px"])).save(sample_dir / f"top_{sort_by}.png")
    with (sample_dir / f"top_{sort_by}.tsv").open("w", encoding="utf-8") as f:
        f.write("\t".join((*TOP_COLUMNS, sort_by, "need_p", "lines_p", "ink_share")) + "\n")
        for n, r in enumerate(top, 1):
            f.write("\t".join((str(n), r["scene"], r["subject"], str(r["seed"]), f"{r[sort_by]:.4f}",
                               f"{r['need_p']:.4f}", f"{r['lines_p']:.4f}", f"{r['ink_share']:.4f}")) + "\n")

    screened = sum(r["screened_in"] for r in rows)
    append_record(cfg.paths.manifest, RunRecord(
        stage=f"{ex['stage']}_rank", seed=cfg.seed, config=config_to_dict(cfg),
        outputs=[str(sample_dir / name) for name in ("leaderboard.jsonl", f"top_{sort_by}.png", f"top_{sort_by}.tsv")],
        metrics={"sampled": len(rows), "screened_in": screened, "on_top_sheet": len(top),
                 "sort_by": sort_by, "checkpoint": str(checkpoint)},
        notes="viewing order only; no image selected or discarded",
    ))
    print(f"{len(rows)} sampled, {screened} passed screening, {len(top)} on {sample_dir / f'top_{sort_by}.png'}", flush=True)


if __name__ == "__main__":
    main()
