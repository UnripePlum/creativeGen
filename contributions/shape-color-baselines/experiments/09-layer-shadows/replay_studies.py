"""Re-render the four Nocturne comparison rows from the archived geometries."""

import argparse
import json
from pathlib import Path

import numpy as np

from render import render_study
from search import OUT


def compare(out):
    chosen = OUT/"clear-set/full-night/connected/branched-2.npz"
    oblique = OUT/"two-turn/oblique-night/connected/solid.npz"
    point = OUT/"point-source/nocturne/box.npz"
    choices = (
        ("nocturne",chosen,.63,.29,(0.,0.),0.,"clear-set/full-night/nocturne/render.json"),
        ("two-turn",oblique,.45,.29,(20.,14.),0.,"two-turn/oblique-night/film/render.json"),
        ("point-unfitted",chosen,.63,.29,(0.,0.),3.4,"point-source/nocturne/baseline/render.json"),
        ("point-refit",point,.38,.28,(0.,0.),3.4,"point-source/nocturne/box-optical/render.json"),
    )
    results = {}
    for tag,source,smooth,edge,angles,distance,recorded in choices:
        folder = out/tag
        render_study(source,folder,(960,540),.11,False,smooth,"gallery",signed=True,penumbra=edge,
                     tilt=angles,tight=True,protect_thin=True,point_distance=distance)
        references = []
        for file in (OUT/recorded,folder/"render.json"):
            local = json.loads(file.read_bytes())
            references.append([state["wall_vs_target_iou"] for state in local if state["wall_vs_target_iou"] is not None])
        np.testing.assert_allclose(*references,rtol=0,atol=1e-8)
        results[tag] = dict(wall_vs_target_iou=references[-1],matches=True)
    (out/"study-replay.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    compare(args.out)
