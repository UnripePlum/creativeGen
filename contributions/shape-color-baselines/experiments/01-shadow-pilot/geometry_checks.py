"""CPU checks for the pilot's coordinate, connectivity, and hole conventions."""

import numpy as np

from geometry import (
    carve,
    hull,
    largest_component,
    largest_hole,
    project,
    retains_hole,
    screen_mask,
)


def run():
    key = np.zeros((129, 129), dtype=bool)
    bird = np.zeros_like(key)
    key[41:85, 34:69] = True
    key[52:61, 42:55] = False
    key[50:58, 69:78] = True
    bird[41:85, 58:86] = True
    bird[44:56, 47:59] = True
    solid = hull(key, bird)
    a, b = (screen_mask(mask, 193) for mask in (key, bird))
    np.testing.assert_array_equal(project(solid, 0, 193), a)
    np.testing.assert_array_equal(project(solid, 90, 193), b)

    point = np.zeros_like(solid)
    point[64, 54, 84] = True
    assert np.argwhere(project(point, 90, 193)).tolist() == [[64, 86]]
    shifted = hull(key, np.roll(bird, 30, axis=0))
    assert tuple(np.where(shifted.any(axis=(1, 2)))[0][[0, -1]]) == (71, 84)
    assert not hull(key, np.zeros_like(key)).any()

    target_hole = largest_hole(a)
    assert np.count_nonzero(target_hole) == 117
    assert retains_hole(a, target_hole)
    opened = a.copy()
    opened[53, :87] = False
    assert not retains_hole(opened, target_hole)
    assert largest_hole(np.zeros_like(a)) is None

    points = np.zeros((6, 6, 6), dtype=bool)
    points[1, 1, 1:3] = True
    points[4, 4, 3:5] = True
    assert np.argwhere(largest_component(points, 1)).tolist() == [[1, 1, 1], [1, 1, 2]]
    assert not largest_component(np.zeros_like(points), 1).any()

    carved = carve(solid, a, b, 6, 2)
    assert 0 < carved.sum() < solid.sum()
    for center, target in ((0, a), (90, b)):
        for delta in (0, -9, -3, 3, 9):
            baseline = project(solid, center + delta, 193)
            reduced = project(carved, center + delta, 193)
            assert not np.any(reduced & ~baseline)
            assert (reduced & target).sum() / (reduced | target).sum() <= (
                (baseline & target).sum() / target.sum() + 1e-12
            )
    print("CPU checks PASS: anchors, rotation sign, rows, holes, connectivity, carving.")


if __name__ == "__main__":
    run()
