import math

import torch

from shadowgen.drawing.components import label_components
from shadowgen.drawing.crisp_ink import CrispInkSpec, crisp_ink
from shadowgen.match.fit import FitSpec, Transform, _params, fit, soft_iou, warp
from shadowgen.match.parse import ParseSpec, ink_classes, parse_draft

SPEC = ParseSpec(parse_px=128, ink_threshold=0.5, ink_share=0.2, border_band_px=2,
                 closing_radii=(1.0, 2.0, 3.0), region_grow_px=1.0, min_region_share=0.05,
                 animal_min_share=0.1, dedupe_iou=0.9)


def _disk(n, cx, cy, r):
    yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def _ring(n, cx, cy, r, w=2.0):
    return _disk(n, cx, cy, r) & ~_disk(n, cx, cy, r - w)


def _drawing():
    """Synthetic draft: a body circle with an eye, a head circle touching it, a leg line, a gap
    in the body outline (closed by the closing ladder)."""
    n = 128
    ink = _ring(n, 60, 70, 30) | _ring(n, 95, 45, 14) | _disk(n, 55, 65, 2.5)
    ink[100:118, 50:52] = True                 # a leg
    ink[69:71, 29:32] = False                  # a 1-2 px gap in the body outline
    img = torch.ones(3, n, n)
    img[:, ink] = 0.0
    return img, ink


def test_parse_finds_body_and_head_regions_with_eye_inside():
    img, _ = _drawing()
    p = parse_draft(img, SPEC)
    assert p.rejected is None
    kinds = [r.kind for r in p.regions]
    assert kinds.count("silhouette") == 1 and kinds.count("enclosed") >= 2
    body = max((r for r in p.regions if r.kind == "enclosed"), key=lambda r: r.share)
    assert body.mask[70, 60] and body.mask[65, 55]          # the eye belongs to the body region
    cls = ink_classes(p.ink, body.mask, 2.0)
    assert cls.features[65, 55] and not cls.boundary[65, 55]
    assert cls.boundary[70, 90] or cls.boundary[70, 89]    # body outline is boundary
    assert cls.outside[110, 51] or cls.outside[110, 50]    # the leg is outside


def test_parse_rejects_border_and_several_animals():
    img, ink = _drawing()
    img2 = img.clone()
    img2[:, 0:3, 40:60] = 0.0
    assert parse_draft(img2, SPEC).rejected == "border"
    n = 128
    two = _ring(n, 35, 64, 20) | _ring(n, 95, 64, 20)
    img3 = torch.ones(3, n, n)
    img3[:, two] = 0.0
    assert parse_draft(img3, SPEC).rejected == "several"


def test_fit_recovers_known_transform():
    n = 96
    yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    region = ((xx - 40) / 22) ** 2 + ((yy - 50) / 10) ** 2 <= 1
    region |= ((xx - 62) / 6) ** 2 + ((yy - 42) / 6) ** 2 <= 1   # asymmetric bump
    truth = Transform(theta=0.6, scale=0.8, tx=0.15, ty=-0.1, mirror=True)
    target = warp(region, _params([truth]), n)[0] > 0.5
    decoy = torch.zeros_like(target)
    decoy[10:20, 10:80] = True
    spec = FitSpec(keep_top=4, rounds=8, samples=64, step_theta=0.15, step_log_scale=0.1,
                   step_shift=0.08, shrink=0.7)
    fits = fit(region, torch.stack([decoy, target]).float(), spec, torch.Generator().manual_seed(0))
    best = fits[0]
    assert best.entry == 1 and best.iou > 0.9
    t = best.transform
    assert t.mirror is True and abs(t.scale - 0.8) < 0.06
    assert abs(math.remainder(t.theta - 0.6, 2 * math.pi)) < 0.1
    assert abs(t.tx - 0.15) < 0.05 and abs(t.ty + 0.1) < 0.05


def test_warp_identity_and_soft_iou():
    m = torch.zeros(32, 32, dtype=torch.bool)
    m[8:20, 10:26] = True
    w = warp(m, _params([Transform(0.0, 1.0, 0.0, 0.0, False)]), 32)
    assert soft_iou(w, m.float()[None]).item() > 0.99


def test_crisp_ink_hysteresis_and_specks():
    img = torch.ones(3, 40, 40)
    img[:, 10, 5:30] = 0.1      # strong stroke
    img[:, 11, 5:30] = 0.4      # weak, attached -> kept
    img[:, 30, 5:30] = 0.4      # weak, not seeded -> dropped
    img[:, 20, 20] = 0.0        # isolated strong speck -> dropped by area
    out = crisp_ink(img, CrispInkSpec(strong=0.25, weak=0.5, min_area_px=4))
    assert out[10, 10] and out[11, 10] and not out[30, 10] and not out[20, 20]
    _, n = label_components(out)
    assert n == 1


def test_opened_body_drops_thin_parts_and_keeps_eye():
    n = 128
    body = _disk(n, 60, 64, 26)
    ink = (body & ~_disk(n, 60, 64, 24))                      # body outline
    ink |= _disk(n, 52, 58, 2.5)                              # eye inside
    for x in (45, 75):                                        # two legs outlined as thin rectangles
        ink[88:112, x - 3] = True
        ink[88:112, x + 3] = True
        ink[111, x - 3: x + 4] = True
    img = torch.ones(3, n, n)
    img[:, ink] = 0.0
    spec = ParseSpec(parse_px=128, ink_threshold=0.5, ink_share=0.2, border_band_px=2,
                     closing_radii=(1.0, 2.0, 3.0), region_grow_px=1.0, min_region_share=0.05,
                     animal_min_share=0.1, dedupe_iou=0.9, paper_quantile=0.9,
                     opening_fracs=(0.15,), include_enclosed=False)
    p = parse_draft(img, spec)
    kinds = [r.kind for r in p.regions]
    assert kinds == ["opened", "silhouette"]
    opened = p.regions[0].mask
    assert opened[64, 60] and opened[58, 52]                  # body and eye
    assert not opened[105, 45] and not opened[105, 75]        # legs dropped
    assert p.regions[1].mask[105, 45]                         # but part of the silhouette
    cls = ink_classes(p.ink, opened, 2.0)
    assert cls.features[58, 52]
    assert cls.outside[105, 42] or cls.outside[105, 48]       # leg outline stays as paper ink


def test_paper_normalisation_reads_tinted_paper_as_paper():
    img, ink = _drawing()
    tinted = img * 0.4                                        # dark gray paper (below the ink threshold), black ink
    plain = parse_draft(tinted, SPEC)
    norm = parse_draft(tinted, ParseSpec(**{**SPEC.__dict__, "paper_quantile": 0.9}))
    assert plain.rejected == "border"                         # without normalisation the paper reads as ink
    assert norm.rejected is None and bool((norm.ink == ink).all())


def test_elongation_and_draft_quality():
    from shadowgen.match.draft_quality import QualitySpec, draft_quality, rank_templates
    from shadowgen.match.fit import elongation
    n = 64
    yy, xx = torch.meshgrid(torch.arange(n).float(), torch.arange(n).float(), indexing="ij")
    long = ((xx - 32) / 24) ** 2 + ((yy - 32) / 6) ** 2 <= 1
    assert elongation(long) > 3.5 and elongation(_disk(n, 32, 32, 12)) < 1.1
    img, _ = _drawing()
    q = draft_quality(img, ParseSpec(**{**SPEC.__dict__, "paper_quantile": 0.9}),
                      QualitySpec(0.9, 0.9, (0.01, 0.2), 0.06, 0.8))
    assert q.passed and q.whiteness > 0.99 and 0 < q.ink_coverage < 0.2 and q.closes
    rows = [{**q.as_dict(), "template": "a"}, {**q.as_dict(), "template": "b", "passed": False}]
    assert rank_templates(rows)[0]["template"] == "a"
