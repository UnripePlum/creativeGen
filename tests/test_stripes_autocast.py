"""The automatic light is the opposite of the subject's colour and makes the subject neutral."""
import numpy as np

from shadowgen.stripes.autocast import AutoCastSpec, auto_cast

SPEC = AutoCastSpec(centre=0.5, floor=0.5, amounts=(0.1, 0.7), extra=0.0)


def _flat(colour):
    return np.tile(np.array(colour, dtype=np.float32)[:, None, None], (1, 16, 16))


def test_red_subject_gets_cyan_light():
    colour, amount = auto_cast(_flat([0.8, 0.1, 0.1]), SPEC)
    assert colour[0] == 0 and abs(colour[1] - colour[2]) < 1e-6
    lit = (1 - amount) * np.array([0.8, 0.1, 0.1]) + amount * colour
    assert lit[0] <= lit[1:].min() + 1e-6


def test_yellow_subject_gets_bluer_light_than_green():
    colour, _ = auto_cast(_flat([0.9, 0.8, 0.2]), SPEC)
    assert colour[2] > colour[1] >= SPEC.floor


def test_neutral_subject_needs_only_the_lowest_amount():
    _, amount = auto_cast(_flat([0.5, 0.5, 0.5]), SPEC)
    assert abs(amount - SPEC.amounts[0]) < 1e-6
