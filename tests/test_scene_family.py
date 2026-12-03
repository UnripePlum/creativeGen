import json

import numpy as np
import pytest

from shadowgen.scene.family import FamilyEntry, ShadowFamily, load_family, save_family
from shadowgen.scene.primitive_family import primitive_family

MUG = {"kind": "mug", "radius": 0.4, "height": 0.9, "handle_major_radius": 0.22,
       "handle_minor_radius": 0.05, "handle_height_frac": 0.5}


def _fam():
    return primitive_family("mug", MUG, [30.0, 60.0], [0.0, 90.0], 64, 16.0, 0.04, 0.75)


def test_round_trip(tmp_path):
    f = _fam()
    save_family(tmp_path / "fam", f)
    g = load_family(tmp_path / "fam")
    assert g.entries == f.entries and g.canvas_px == 64 and g.px_per_world == 16.0
    assert g.source["kind"] == "primitive" and g.source["name"] == "mug"
    for k in ("shadow", "footprint", "object_rgb"):
        assert np.array_equal(getattr(g, k), getattr(f, k)) and getattr(g, k).dtype == np.uint8
    assert not list((tmp_path / "fam").glob("*.tmp"))


def test_convention_shadow_to_plus_x_and_centred_object():
    f = _fam()
    n, h = f.shadow.shape[0], f.canvas_px
    assert n == 4 and [e.elevation_deg for e in f.entries] == [30.0, 30.0, 60.0, 60.0]
    for i in range(n):
        rows, cols = np.nonzero(f.footprint[i] > 127)
        assert abs(cols.mean() - (h - 1) / 2) < 3 and abs(rows.mean() - (h - 1) / 2) < 3
        visible = (f.shadow[i] > 127) & (f.footprint[i] <= 127)
        assert np.nonzero(visible)[1].mean() > h / 2          # shadow falls towards image right
        # the cast shadow includes the paper under the body (not under the raised handle)
        assert (f.shadow[i][f.footprint[i] > 127] > 127).mean() > 0.85
    # lower light -> longer shadow
    assert (f.shadow[0] > 127).sum() > (f.shadow[2] > 127).sum()
    # yaw 90 moves the handle (on +y at yaw 0) to -x: footprint extends further left
    left0 = np.nonzero(f.footprint[0] > 127)[1].min()
    left90 = np.nonzero(f.footprint[1] > 127)[1].min()
    assert left90 < left0


def test_load_rejects_bad_files(tmp_path):
    f = _fam()
    d = save_family(tmp_path / "fam", f)
    meta = json.loads((d / "family.json").read_text())
    meta["schema"] = 2
    (d / "family.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        load_family(d)
    with pytest.raises(ValueError):
        save_family(tmp_path / "bad", ShadowFamily(64, 16.0, {"kind": "primitive", "name": "x"},
                                                   (FamilyEntry(0, 30.0, 0.0),),
                                                   f.shadow[:1].astype(np.float32), f.footprint[:1], f.object_rgb[:1]))


def test_footprint_has_no_raster_gaps_when_pixels_are_smaller_than_the_point_pitch():
    # 56 px/world -> pixel 0.018 < pitch 0.02: every row of the sphere's footprint must be one run
    f = primitive_family("sphere", {"kind": "sphere", "radius": 0.5}, [30.0], [0.0], 128, 56.0, 0.02, 1.5)
    m = f.footprint[0] > 127
    rows = [np.nonzero(r)[0] for r in m if r.any()]
    assert all(r[-1] - r[0] + 1 == r.size for r in rows)
    cols = [np.nonzero(c)[0] for c in m.T if c.any()]
    assert all(c[-1] - c[0] + 1 == c.size for c in cols)
    assert len(rows) == len(cols)  # no fully empty row or column inside the disc
