"""Score every template-check draft automatically and pick the draft template (CPU, no model).

Usage:
  python scripts/template_search_v3b.py --exp configs/spikes/drawing_v3b.yaml
Reads the template-check drafts from the manifest (stage ``drafts.stage``, phase
"template_check"), computes ``match.draft_quality`` for each, ranks templates by pass rate and
then interior ink, appends one manifest record per draft plus one with the ranking and the choice,
and writes <output_dir>/template_search.json and a contact sheet (rows = templates).
"""
from __future__ import annotations

import argparse
import json

from shadowgen.config import add_config_arguments, config_to_dict, load_config_from_args
from shadowgen.manifest import RunRecord, append_record, read_records
from shadowgen.match.draft_quality import QualitySpec, draft_quality, rank_templates
from shadowgen.match.parse import ParseSpec
from shadowgen.report.images import load_png
from shadowgen.report.pair_sheet import pair_sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex = cfg.experiment
    d, ts = ex["drafts"], ex["template_search"]
    root = cfg.root / ex["output_dir"]
    pspec = ParseSpec(**{k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in ex["match"]["parse"].items()
                         if k in ParseSpec.__dataclass_fields__})
    qspec = QualitySpec(ts["paper_quantile"], ts["whiteness_level"], tuple(ts["ink_band"]),
                        ts["interior_erode_frac"], ts["closes_min_ratio"])
    snapshot = config_to_dict(cfg)
    latest = {}
    for r in read_records(cfg.paths.manifest):
        m = r.get("metrics", {})
        if r["stage"] == d["stage"] and m.get("phase") == "template_check":
            latest[(m["template"], m["subject"], r["seed"])] = root / "drafts" / m["draft_png"]
    rows = []
    for (template, subject, seed), path in sorted(latest.items()):
        q = draft_quality(load_png(path, 3), pspec, qspec)
        row = {"template": template, "subject": subject, "seed": seed, **q.as_dict()}
        rows.append(row)
        append_record(cfg.paths.manifest, RunRecord(ts["stage"], seed, {"run": snapshot}, [str(path)], row))
    ranking = rank_templates(rows)
    choice = ranking[0]["template"]
    append_record(cfg.paths.manifest, RunRecord(ts["stage"], -1, {"run": snapshot}, [],
                                                {"ranking": ranking, "chosen_template": choice,
                                                 "rule": "pass rate desc, then interior ink asc"}))
    (root / "template_search.json").write_text(json.dumps({"ranking": ranking, "chosen": choice, "rows": rows},
                                                          indent=2), encoding="utf-8")
    templates = [e["template"] for e in ranking]
    keys = sorted({(r["subject"], r["seed"]) for r in rows})
    grid = [[(latest[(t, s, sd)],) if (t, s, sd) in latest else None for s, sd in keys] for t in templates]
    labels = [f"{e['template']}: pass {e['pass_rate']:.2f} interior {e['interior_ink']:.3f} ink {e['ink_coverage']:.3f} "
              f"white {e['whiteness']:.2f} closes {e['closes_rate']:.2f}" for e in ranking]
    pair_sheet(grid, labels, [f"{s} s{sd}" for s, sd in keys], "template search (ranked)", 128).save(root / "template_search.png")
    for e in ranking:
        print(f"{e['template']:8s} pass {e['pass_rate']:.2f} interior {e['interior_ink']:.3f} ink {e['ink_coverage']:.3f} "
              f"band {e['in_band_rate']:.2f} white {e['whiteness']:.2f} closes {e['closes_rate']:.2f}")
    print(f"chosen: {choice}")


if __name__ == "__main__":
    main()
