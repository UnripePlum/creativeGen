"""How well does each metric variant track human ratings? (no GPU, no model)

Usage:
  python scripts/label_agreement.py --exp configs/spikes/drawing_trainfree.yaml --labels A.json [B.json ...]
Reads <output_dir>/<rescore.out_subdir>/metric_variants.jsonl (from rescore_drawing_metrics.py)
and the label files exported by review.html; prints every metric variant sorted by AUC and writes
``agreement.json`` next to the metric table.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.metrics.label_agreement import load_label_files, variant_agreement


def fmt(v: float) -> str:
    return "   nan" if math.isnan(v) else f"{v:6.3f}"


ID_KEYS = ("sample_id", "run_name", "shape", "subject", "method", "seed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    parser.add_argument("--labels", type=Path, nargs="+", required=True, help="exported label JSON files")
    args = parser.parse_args()
    cfg = load_config_from_args(args)
    ex, ag = cfg.experiment, cfg.experiment["agreement"]
    mdir = cfg.root / ex["output_dir"] / ex["rescore"]["out_subdir"]
    rows = [json.loads(line) for line in (mdir / "metric_variants.jsonl").read_text(encoding="utf-8").splitlines() if line]
    ratings = load_label_files(args.labels)
    unknown = set(ratings) - {r["sample_id"] for r in rows}
    if unknown:
        print(f"warning: {len(unknown)} labelled sample ids are not in the metric table")
    keys = [k for k in rows[0] if k not in ID_KEYS]
    k = int(ag["top_k"])
    table = variant_agreement(rows, ratings, keys, k, float(ag["positive_min"]), float(ag["negative_max"]))

    first = table[0] if table else {}
    print(f"rated samples: {first.get('n', 0)}  positives: {first.get('n_pos', 0)}  negatives: {first.get('n_neg', 0)}")
    print(f"{'metric':45s} {'AUC':>6s} {'spearman':>9s} {f'top{k}=2':>8s}")
    for e in table:
        print(f"{e['metric']:45s} {fmt(e['auc'])} {fmt(e['spearman']):>9s} {e[f'top_{k}_rated_2']:8d}")
    out = mdir / "agreement.json"
    out.write_text(json.dumps({"label_files": [str(p) for p in args.labels], "table": table}, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
