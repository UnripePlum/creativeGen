"""Tests for the cubical surface and its directional projection."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from voxel_mesh import export_obj, read_obj, wall_shadow


class MeshChecks(unittest.TestCase):
    def test_shared_face_removed_and_obj_round_trip(self):
        volume = np.zeros((9, 9, 9), dtype=bool)
        volume[4, 5, 2:4] = True
        with tempfile.TemporaryDirectory() as folder:
            obj = Path(folder) / "two.obj"
            export_obj(volume, obj)
            vertices, faces = read_obj(obj)
        self.assertEqual(len(faces), 10)
        self.assertEqual(len(vertices), 12)
        self.assertEqual(np.argwhere(wall_shadow(vertices, faces, 0, 9, 13)).tolist(),
                         [[4, 4], [4, 5]])
        self.assertEqual(np.argwhere(wall_shadow(vertices, faces, 90, 9, 13)).tolist(), [[4, 7]])

    def test_cube_footprint_can_cover_two_bins_at_oblique_angle(self):
        volume = np.zeros((9, 9, 9), dtype=bool)
        volume[4, 5, 4] = True
        with tempfile.TemporaryDirectory() as folder:
            obj = Path(folder) / "one.obj"
            export_obj(volume, obj)
            vertices, faces = read_obj(obj)
        self.assertEqual(np.argwhere(wall_shadow(vertices, faces, 45, 9, 13)).tolist(),
                         [[4, 6], [4, 7]])


if __name__ == "__main__":
    unittest.main()
