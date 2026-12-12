# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline unit tests for the spawnable gear collection (all 4 sizes) and sun-gear scene layout."""

from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np

_SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forgis.assets.gears import (  # noqa: E402
    GEAR_KITS,
    GEAR_PARTS,
    GEAR_SIZES,
    compute_sun_gear_scene_layout,
    load_welded_stl,
)
from forgis.assets.ur12e_cell import (  # noqa: E402
    CARRIER_XY_RADIUS_M,
    PLATEAU_TOP_Z,
    TABLE_CENTER_XY,
    TCP_HEIGHT_OVER_TABLE_M,
    TCP_TARGET_POS,
)


class TestGearCollectionAssets(unittest.TestCase):
    def test_sizes_and_colors_smallest_to_biggest(self) -> None:
        self.assertEqual(GEAR_SIZES, ("130mm", "140mm", "150mm", "160mm"))
        colors = tuple(GEAR_KITS[s].color_name for s in GEAR_SIZES)
        self.assertEqual(colors, ("red", "green", "black", "yellow"))

        # Verify carrier outer diameters are strictly increasing
        ods = [GEAR_KITS[s].carrier_od_m for s in GEAR_SIZES]
        self.assertEqual(ods, sorted(ods))
        self.assertEqual(len(set(ods)), 4)

    def test_all_16_metric_stls_exist_and_weld_cleanly(self) -> None:
        for size in GEAR_SIZES:
            spec = GEAR_KITS[size]
            for part in GEAR_PARTS:
                stl_path = spec.stl_path(part)
                self.assertTrue(stl_path.is_file(), f"Missing STL: {stl_path}")
                verts, faces = load_welded_stl(stl_path)
                self.assertEqual(verts.ndim, 2)
                self.assertEqual(verts.shape[1], 3)
                self.assertEqual(faces.ndim, 2)
                self.assertEqual(faces.shape[1], 3)
                self.assertGreater(len(verts), 100)
                self.assertGreater(len(faces), 100)
                # Welded mesh must have far fewer unique vertices than 3 * num_faces
                self.assertLess(len(verts), len(faces))

                mn = verts.min(axis=0)
                mx = verts.max(axis=0)
                # Bottom at z = 0.000 m, centered around (0, 0) in XY
                self.assertAlmostEqual(float(mn[2]), 0.0, places=4)
                self.assertAlmostEqual(float(0.5 * (mn[0] + mx[0])), 0.0, places=3)
                self.assertAlmostEqual(float(0.5 * (mn[1] + mx[1])), 0.0, places=3)

                if part == "carrier":
                    self.assertAlmostEqual(float(mx[0] - mn[0]), spec.carrier_od_m, places=3)
                    self.assertAlmostEqual(float(mx[2]), spec.carrier_total_height_m, places=4)
                elif part == "ring":
                    self.assertAlmostEqual(float(mx[0] - mn[0]), spec.carrier_od_m, places=3)
                    self.assertAlmostEqual(float(mx[2]), spec.gear_height_m, places=4)
                else:
                    self.assertAlmostEqual(float(mx[2]), spec.gear_height_m, places=4)
                    self.assertAlmostEqual(float(mx[0] - mn[0]), spec.gear_od_m, places=3)


class TestSunGearSceneLayout(unittest.TestCase):
    def test_layout_geometry_and_vertical_clearance_all_sizes(self) -> None:
        rng = np.random.default_rng(42)
        for size in GEAR_SIZES:
            spec = GEAR_KITS[size]
            # Sample random carrier offset inside 10 mm radius disk
            r = CARRIER_XY_RADIUS_M * math.sqrt(float(rng.random()))
            theta = 2.0 * math.pi * float(rng.random())
            offset_xy = (r * math.cos(theta), r * math.sin(theta))
            planet_yaws = tuple(float(x) for x in rng.uniform(0.0, 2.0 * math.pi, size=4))
            sun_yaw = float(rng.uniform(0.0, 2.0 * math.pi))

            layout = compute_sun_gear_scene_layout(
                kit_size=size,
                table_center_xy=TABLE_CENTER_XY,
                table_top_z=PLATEAU_TOP_Z,
                tcp_height_over_table=TCP_HEIGHT_OVER_TABLE_M,
                carrier_offset_xy=offset_xy,
                planet_yaws_rad=planet_yaws,
                sun_yaw_rad=sun_yaw,
            )

            # 1. TCP sits 45 mm over the table at table center
            self.assertEqual(layout["tcp_pos"], TCP_TARGET_POS)
            self.assertAlmostEqual(layout["tcp_pos"][2] - PLATEAU_TOP_Z, 0.045, places=9)

            # 2. Carrier sits on table top within 10 mm radius under TCP
            cx, cy, cz = layout["carrier_pos"]
            self.assertAlmostEqual(cz, PLATEAU_TOP_Z, places=9)
            radial_dist = math.hypot(cx - TABLE_CENTER_XY[0], cy - TABLE_CENTER_XY[1])
            self.assertLessEqual(radial_dist, CARRIER_XY_RADIUS_M + 1e-12)

            # 3. Four planets sit on the 4 carrier pegs at exact orbit radius & seat height
            planet_poses = layout["planet_poses"]
            self.assertEqual(len(planet_poses), 4)
            for idx, ((px, py, pz), pyaw) in enumerate(planet_poses):
                self.assertAlmostEqual(math.hypot(px - cx, py - cy), spec.peg_orbit_radius_m, places=9)
                self.assertAlmostEqual(pz, PLATEAU_TOP_Z + spec.planet_seat_z_m + 0.0002, places=9)
                self.assertAlmostEqual(pyaw, planet_yaws[idx], places=9)

            # 4. Sun gear middle sits at TCP, and its bottom cleanly clears the seated planet tops
            sx, sy, sz = layout["sun_pos"]
            self.assertAlmostEqual(sx, TABLE_CENTER_XY[0], places=9)
            self.assertAlmostEqual(sy, TABLE_CENTER_XY[1], places=9)
            self.assertAlmostEqual(sz + spec.gear_half_height_m, TCP_TARGET_POS[2], places=9)
            planet_top_z = PLATEAU_TOP_Z + spec.planet_seat_z_m + spec.gear_height_m
            vertical_clearance = sz - planet_top_z
            self.assertGreater(vertical_clearance, 0.013, f"Expected >13 mm clearance for {size}")


if __name__ == "__main__":
    unittest.main()
