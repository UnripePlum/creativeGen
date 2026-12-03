"""Write the blind human-rating page for spike-1 samples (no GPU, no model).

Usage:
  python scripts/build_review_page.py --exp configs/spikes/drawing_trainfree.yaml
Writes <output_dir>/<review.out_subdir>/review.html (static page, localStorage only) and samples.json
(input of the artifact page in web/rating_page) for the union of ``experiment.review.runs``,
in a fixed shuffled order (``review.shuffle_seed``). Images are copied (resized, JPEG) next to
the page under opaque names derived from the sample id, so file names do not reveal the method.
"""
from __future__ import annotations

import argparse
import random

from shadowgen.config import add_config_arguments, load_config_from_args
from shadowgen.report.images import save_resized_jpeg
from shadowgen.report.review_page import ReviewItem, write_review_page
from shadowgen.report.review_samples import RatingItem, write_review_samples
from shadowgen.report.samples import load_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arguments(parser)
    cfg = load_config_from_args(parser.parse_args())
    ex, rv = cfg.experiment, cfg.experiment["review"]
    root = cfg.root / ex["output_dir"]
    page = root / rv["out_subdir"] / "review.html"

    samples = sorted(load_samples(cfg.paths.manifest, ex["stage"], list(rv["runs"]), root),
                     key=lambda s: s.sample_id)
    random.Random(rv["shuffle_seed"]).shuffle(samples)

    def copy(src, sid: str, view: str) -> str:
        rel = f'{rv["image_subdir"]}/{sid}_{view}.jpg'
        save_resized_jpeg(src, page.parent / rel, rv["image_px"], rv["jpeg_quality"])
        return rel

    rated = [RatingItem(s.sample_id, s.subject, copy(s.composite, s.sample_id, "c"), copy(s.lines, s.sample_id, "l"))
             for s in samples]
    items = [ReviewItem(r.sample_id, r.composite, r.lines) for r in rated]
    write_review_page(page, rv["name"], items, rv["strings"])
    samples_json = write_review_samples(page.parent / "samples.json", rv["name"], rated)
    print(f"{page} ({len(items)} samples)")
    print(f"{samples_json} (artifact page input, images in {rv['image_subdir']}/)")


if __name__ == "__main__":
    main()
