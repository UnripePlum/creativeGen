"""Debug probe: which Gaussians of a drawn_object checkpoint cast its shadow, and are they visible?

For each run directory under ``--root`` (holding ``checkpoint.pt`` from scripts/drawn_object.py) it
writes ``probe/``: the object seen from the light over a grey and a magenta background, its alpha,
and the cast shadow from (a) all Gaussians and (b) only Gaussians with opacity >= ``--opaque``;
plus ``probe.json`` with opacity/colour statistics of the Gaussians. Diagnostics only, no training.
Run: python -m shadowgen.gpu_guard -- python scripts/probe_shadow_caster.py --root outputs/spikes/drawn_object_top
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from shadowgen.object3d import cutout
from shadowgen.object3d.cameras import orbit_cameras
from shadowgen.object3d.gaussians import ActivatedGaussians, activate, load_checkpoint
from shadowgen.object3d.render import RasterSettings, render
from shadowgen.object3d.shadow import ShadowSettings, render_shadow_layers
from shadowgen.report.images import save_png


def subset(g: ActivatedGaussians, keep: torch.Tensor) -> ActivatedGaussians:
    return ActivatedGaussians(*(getattr(g, k)[keep] for k in ("means", "quats", "scales", "opacities", "colors")))


def probe(run: Path, opaque: float, device: str) -> dict:
    params, payload = load_checkpoint(run / "checkpoint.pt", device)
    spec = payload["config"]["experiment"]
    lay = cutout.Layout(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in payload["layout"].items()})
    g = activate({k: v.detach() for k, v in params.items()})
    settings = ShadowSettings.from_spec(spec["export"]["shadow"])
    raster = RasterSettings.from_spec(spec["render"]["raster"])
    cv = cutout.canvas(lay, 256, 0.1)
    out = run / "probe"
    out.mkdir(exist_ok=True)
    aim = [-lay.thickness / 2, 0.0, lay.height / 2]
    cam = orbit_cameras(torch.tensor([lay.light.azimuth_deg]), torch.tensor([lay.elevation_deg]),
                        torch.tensor([3.0]), torch.tensor([40.0]), aim, 512)
    with torch.no_grad():
        for name, bg in (("grey", [0.5, 0.5, 0.5]), ("magenta", [1.0, 0.0, 1.0])):
            r = render(g, cam, raster, backgrounds=torch.tensor([bg], device=device))
            save_png(r.rgb[0].clamp(0, 1).permute(2, 0, 1).cpu(), out / f"from_light_{name}.png")
        save_png(r.alpha[0].clamp(0, 1).permute(2, 0, 1).cpu(), out / "from_light_alpha.png")
        keep = g.opacities >= opaque
        all_s = render_shadow_layers(g, lay.light, cv, settings).shadow
        opq_s = render_shadow_layers(subset(g, keep), lay.light, cv, settings).shadow
    save_png(1 - all_s.cpu(), out / "shadow_all.png")
    save_png(1 - opq_s.cpu(), out / f"shadow_opacity_ge_{opaque}.png")
    lum = g.colors.mean(-1)
    stats = {"n": int(len(lum)), "opaque_share": float(keep.float().mean()),
             "opacity_quantiles": [round(float(q), 3) for q in torch.quantile(g.opacities, torch.tensor([.1, .25, .5, .75, .9], device=device))],
             "bright_share_lum_gt_0.9": float((lum > 0.9).float().mean()),
             "shadow_area_all": float((all_s > 0.5).float().mean()),
             "shadow_area_opaque": float((opq_s > 0.5).float().mean())}
    (out / "probe.json").write_text(json.dumps(stats, indent=1))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--opaque", type=float, default=0.3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    for run in sorted(p.parent for p in a.root.glob("*/checkpoint.pt")):
        print(run.name, json.dumps(probe(run, a.opaque, a.device)))


if __name__ == "__main__":
    main()
