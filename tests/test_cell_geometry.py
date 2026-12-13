# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline unit tests for the Forgis UR12e + Robotiq 2F-140 cell geometry."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

_SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forgis.assets.ur12e_cell import (  # noqa: E402
    BASE_PLATE_BOTTOM_Z,
    BASE_PLATE_POS,
    BASE_PLATE_SIZE,
    BASE_PLATE_TOP_Z,
    CLOSED_CENTERLINE_Y_M,
    FINGER4_BOTTOM_TO_TCP_Z_M,
    FINGER4_BOTTOM_X_M,
    FINGER4_TOP_X_M,
    FINGERTIP_STL_PATH,
    GROUND_PLANE_Z,
    PLATEAU_BOTTOM_Z,
    PLATEAU_POS,
    PLATEAU_SIZE,
    PLATEAU_TOP_Z,
    PLATEAU_Y_MAX,
    PLATEAU_Y_MIN,
    ROBOT_BASE_POS,
    ROBOT_BASE_ROT_XYZW,
    TCP_X_IN_FINGER_M,
    build_fingertip_mesh_in_finger_frame,
)


class TestUR12eCellGeometry(unittest.TestCase):
    def test_robot_origin_and_quaternion_xyzw(self) -> None:
        self.assertEqual(ROBOT_BASE_POS, (0.0, 0.0, 0.0))
        self.assertEqual(ROBOT_BASE_ROT_XYZW, (0.0, 0.0, 0.0, 1.0))

    def test_base_plate_geometry(self) -> None:
        self.assertEqual(BASE_PLATE_SIZE, (0.40, 0.40, 0.020))
        self.assertAlmostEqual(BASE_PLATE_TOP_Z, 0.000, places=9)
        self.assertAlmostEqual(BASE_PLATE_BOTTOM_Z, -0.020, places=9)
        self.assertAlmostEqual(BASE_PLATE_POS[0], 0.0, places=9)
        self.assertAlmostEqual(BASE_PLATE_POS[1], 0.0, places=9)
        self.assertAlmostEqual(BASE_PLATE_POS[2], -0.010, places=9)

    def test_plateau_geometry(self) -> None:
        self.assertEqual(PLATEAU_SIZE, (2.00, 2.00, 0.025))
        self.assertAlmostEqual(PLATEAU_TOP_Z, 0.005, places=9)
        self.assertAlmostEqual(PLATEAU_TOP_Z - ROBOT_BASE_POS[2], 0.005, places=9)
        self.assertAlmostEqual(PLATEAU_BOTTOM_Z, -0.020, places=9)
        self.assertAlmostEqual(PLATEAU_Y_MIN, 0.200, places=9)
        self.assertAlmostEqual(PLATEAU_Y_MAX, 2.200, places=9)
        self.assertAlmostEqual(PLATEAU_POS[0], 0.0, places=9)
        self.assertAlmostEqual(PLATEAU_POS[1], 1.200, places=9)
        self.assertAlmostEqual(PLATEAU_POS[2], -0.0075, places=9)

    def test_no_overlap_and_flush_ground(self) -> None:
        self.assertGreaterEqual(PLATEAU_Y_MIN, 0.5 * BASE_PLATE_SIZE[1])
        self.assertAlmostEqual(GROUND_PLANE_Z, -0.020, places=9)

    def test_mirrored_cad_pink_fingertips_and_51mm_tcp(self) -> None:
        self.assertTrue(FINGERTIP_STL_PATH.is_file(), f"Missing converted fingertip STL: {FINGERTIP_STL_PATH}")
        self.assertAlmostEqual(FINGER4_BOTTOM_TO_TCP_Z_M, 0.051, places=9)
        self.assertAlmostEqual(TCP_X_IN_FINGER_M - FINGER4_BOTTOM_X_M, 0.051, places=9)

        verts_l, faces_l = build_fingertip_mesh_in_finger_frame("left")
        verts_r, faces_r = build_fingertip_mesh_in_finger_frame("right")

        # Exact mirror symmetry across y = 0
        np.testing.assert_allclose(verts_r[:, 0], verts_l[:, 0], atol=1e-7)
        np.testing.assert_allclose(verts_r[:, 1], -verts_l[:, 1], atol=1e-7)
        np.testing.assert_allclose(verts_r[:, 2], verts_l[:, 2], atol=1e-7)

        # Mounted flush with Finger4 top and inner centerline at ±CLOSED_CENTERLINE_Y_M
        self.assertAlmostEqual(float(verts_l[:, 0].min()), FINGER4_TOP_X_M, places=4)
        self.assertAlmostEqual(float(verts_l[:, 1].min()), CLOSED_CENTERLINE_Y_M, places=4)
        self.assertAlmostEqual(float(verts_r[:, 1].max()), -CLOSED_CENTERLINE_Y_M, places=4)
        self.assertAlmostEqual(float(0.5 * (verts_l[:, 2].min() + verts_l[:, 2].max())), 0.0, places=4)

        # Distal tip clears the bottom of a 16 mm sun gear centered at TCP (TCP + 8 mm)
        tip_x = float(verts_l[:, 0].max())
        self.assertGreater(tip_x, TCP_X_IN_FINGER_M)
        self.assertLess(tip_x, TCP_X_IN_FINGER_M + 0.008)

        # Positive signed volume on both left and mirrored right meshes (outward normals preserved)
        def signed_volume(v: np.ndarray, f: np.ndarray) -> float:
            t = v[f].astype(np.float64)
            return float(np.sum(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2]))) / 6.0)

        vol_l = signed_volume(verts_l, faces_l)
        vol_r = signed_volume(verts_r, faces_r)
        self.assertGreater(vol_l, 1e-5)
        self.assertAlmostEqual(vol_l, vol_r, places=9)


if __name__ == "__main__":
    unittest.main()
