"""The automatic light: a family that cannot show the subject's colour, and a light that makes it neutral."""
import numpy as np
import pytest

from shadowgen.stripes.autocast import AutoCastSpec, auto_cast, subject_hue
from shadowgen.stripes.wavebands import FAMILIES, constrain, violations

SPEC = AutoCastSpec(centre=0.5, floor=0.5, amounts=(0.1, 0.7), extra=0.0, secondary=0.6)
SUBJECTS = {"red": [0.8, 0.1, 0.1], "yellow": [0.9, 0.8, 0.2], "green": [0.2, 0.7, 0.3], "cyan": [0.3, 0.7, 0.65],
            "blue": [0.2, 0.3, 0.8], "magenta": [0.8, 0.2, 0.7]}


def _flat(colour):
    return np.tile(np.array(colour, dtype=np.float32)[:, None, None], (1, 16, 16))


@pytest.mark.parametrize("hue", sorted(SUBJECTS))
def test_family_matches_hue_and_light_makes_subject_fit(hue):
    assert subject_hue(np.array(SUBJECTS[hue]), SPEC.secondary) == hue
    colour, amount, family = auto_cast(_flat(SUBJECTS[hue]), SPEC)
    assert FAMILIES[family].subject == hue
    lit = (1 - amount) * _flat(SUBJECTS[hue]) + amount * colour[:, None, None]
    assert violations(lit, family, 1e-5) == 0


def test_skin_counts_as_red():
    assert subject_hue(np.array([0.85, 0.65, 0.55]), SPEC.secondary) == "red"


def test_neutral_subject_needs_only_the_lowest_amount():
    _, amount, _ = auto_cast(_flat([0.5, 0.5, 0.5]), SPEC)
    assert abs(amount - SPEC.amounts[0]) < 1e-6
