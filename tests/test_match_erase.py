import torch

from shadowgen.match.assemble_match import erase_body


def test_erase_body_removes_outline_and_fill_keeps_small_inner_marks_and_outside_strokes():
    size = 64
    region = torch.zeros(size, size, dtype=torch.bool)
    region[16:48, 16:48] = True
    ink = torch.zeros_like(region)
    ink[16, 16:48] = ink[47, 16:48] = ink[16:48, 16] = ink[16:48, 47] = True   # body outline
    ink[30:32, 24:26] = True                                                   # eye (small, inner)
    ink[20:44, 36:40] = True                                                   # big inner pattern
    ink[48:60, 30] = True                                                      # leg below the body
    erased = erase_body(ink, region, band_px=2, feature_max_frac=0.01)
    assert erased[16, 30] and erased[30, 16] and erased[30, 38]                # outline and pattern go
    assert not erased[30, 24]                                                  # the eye stays
    assert not erased[58, 30]                                                  # the leg outside stays
    assert not (erased & ~ink).any()
