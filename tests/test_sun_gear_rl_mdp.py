# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline unit tests for the sun-gear RL MDP math (D6 mount, virtual wrench, Cartesian servo, rewards, curriculum).

Runs completely offline without Isaac Sim / Kit (and even without PyTorch / Isaac Lab installed)
using the pure-NumPy reference math shared with the GPU training implementation.
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import sys
import unittest

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from forgis.assets.gears import GEAR_KITS, GEAR_SIZES  # noqa: E402
from forgis.assets.ur12e_cell import (  # noqa: E402
    D6_MOUNT_LIN_DAMPING_NS_M,
    D6_MOUNT_LIN_STIFFNESS_N_M,
    D6_MOUNT_ROT_DAMPING_NMS_RAD,
    D6_MOUNT_ROT_STIFFNESS_NM_RAD,
    NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M,
    TOP_DOWN_WRIST_QUAT_XYZW,
    WRIST_TO_TCP_Z_M,
)


def _load_mdp_submodule(name: str):
    """Load an MDP submodule directly so pure-Python/NumPy helpers can be tested without Isaac Lab."""
    try:
        return importlib.import_module(f"forgis.tasks.balance.mdp.{name}")
    except ModuleNotFoundError:
        mod_name = f"_offline_mdp_{name}"
        mod_path = _SRC_DIR / "forgis" / "tasks" / "balance" / "mdp" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module


_d6_mount = _load_mdp_submodule("d6_mount")
_actions = _load_mdp_submodule("actions")
_rewards = _load_mdp_submodule("rewards")
_curriculums = _load_mdp_submodule("curriculums")


class TestGearSpecsAndUniversalZ(unittest.TestCase):
    def test_kit_derived_properties_and_size_blind_seat_midpoint(self) -> None:
        seat_tcp_zs = []
        for size in GEAR_SIZES:
            spec = GEAR_KITS[size]
            self.assertAlmostEqual(spec.planet_top_z_m, spec.planet_seat_z_m + spec.gear_height_m, places=9)
            self.assertAlmostEqual(spec.sun_seat_z_m, spec.carrier_plate_thickness_m, places=9)
            self.assertAlmostEqual(spec.tooth_pitch_rad, 2.0 * math.pi / spec.sun_teeth, places=9)
            seat_tcp_zs.append(spec.sun_seat_z_m + spec.gear_half_height_m)

        # Universal size-blind nominal TCP seat height must be exact midpoint between 14.0 mm and 15.0 mm
        self.assertAlmostEqual(
            NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M, 0.5 * (min(seat_tcp_zs) + max(seat_tcp_zs)), places=9
        )


class TestD6MountAndVirtualWrench(unittest.TestCase):
    def test_zero_preload_for_arbitrary_wrist_yaw_and_eccentricity(self) -> None:
        rng = np.random.default_rng(7)
        q_top = np.asarray(TOP_DOWN_WRIST_QUAT_XYZW, dtype=np.float64)
        k_lin = np.asarray(D6_MOUNT_LIN_STIFFNESS_N_M, dtype=np.float64)
        d_lin = np.asarray(D6_MOUNT_LIN_DAMPING_NS_M, dtype=np.float64)
        k_rot = np.asarray(D6_MOUNT_ROT_STIFFNESS_NM_RAD, dtype=np.float64)
        d_rot = np.asarray(D6_MOUNT_ROT_DAMPING_NMS_RAD, dtype=np.float64)
        gear_half_h = 0.008
        sun_mass = GEAR_KITS["130mm"].mass_sun_kg

        for _ in range(10):
            psi = float(rng.uniform(-math.pi, math.pi))
            q_yaw = np.array([0.0, 0.0, math.sin(0.5 * psi), math.cos(0.5 * psi)], dtype=np.float64)
            eef_quat = _d6_mount.quat_mul_xyzw_np(q_yaw, q_top)
            eef_pos = np.array([0.0, 1.20, 0.28], dtype=np.float64)

            ecc_xy = (float(rng.uniform(-0.0008, 0.0008)), float(rng.uniform(-0.0008, 0.0008)))
            ecc_z = float(rng.uniform(-0.001, 0.001))
            tilt = (float(rng.uniform(-0.017, 0.017)), float(rng.uniform(-0.017, 0.017)))
            l_pos0, l_quat0 = _d6_mount.compute_d6_mount_local_frame_xyzw(
                ecc_xy_m=ecc_xy, ecc_z_m=ecc_z, tilt_xy_rad=tilt, wrist_to_tcp_z_m=WRIST_TO_TCP_Z_M
            )
            l_pos0_np = np.asarray(l_pos0, dtype=np.float64)
            l_quat0_np = np.asarray(l_quat0, dtype=np.float64)

            # Spawn sun at equilibrium sag under gravity (-m*g/k_z) -> tared wrench must be ~0.0 N!
            p0_w = eef_pos + _d6_mount.quat_apply_xyzw_np(eef_quat, l_pos0_np)
            q0_w = _d6_mount.quat_mul_xyzw_np(eef_quat, l_quat0_np)
            sag_w = np.array([0.0, 0.0, -(sun_mass * 9.81) / k_lin[2]], dtype=np.float64)
            # For small tilt, sag in world -Z is almost pure local -Z; check exact zero deflection when gravity=0
            sun_pos_zero = p0_w - _d6_mount.quat_apply_xyzw_np(q0_w, np.array([0.0, 0.0, gear_half_h]))
            wrench_zero_g = _d6_mount.compute_d6_spring_wrench_np(
                eef_pos_w=eef_pos,
                eef_quat_xyzw=eef_quat,
                eef_lin_vel_w=np.zeros(3),
                eef_ang_vel_w=np.zeros(3),
                sun_pos_w=sun_pos_zero,
                sun_quat_xyzw=q0_w,
                sun_lin_vel_w=np.zeros(3),
                sun_ang_vel_w=np.zeros(3),
                local_pos0=l_pos0_np,
                local_quat0_xyzw=l_quat0_np,
                gear_half_height_m=gear_half_h,
                k_lin=k_lin,
                d_lin=d_lin,
                k_rot=k_rot,
                d_rot=d_rot,
                sun_mass_kg=0.0,
            )
            np.testing.assert_allclose(wrench_zero_g, np.zeros(6), atol=1e-9)

            # With zero tilt and real mass at static gravity sag -> tared wrench reads 0.0 N
            l_pos_nom, l_quat_nom = _d6_mount.compute_d6_mount_local_frame_xyzw()
            p0_nom = eef_pos + _d6_mount.quat_apply_xyzw_np(eef_quat, np.asarray(l_pos_nom))
            q0_nom = _d6_mount.quat_mul_xyzw_np(eef_quat, np.asarray(l_quat_nom))
            sun_pos_sag = p0_nom + sag_w - np.array([0.0, 0.0, gear_half_h])
            wrench_free_air = _d6_mount.compute_d6_spring_wrench_np(
                eef_pos_w=eef_pos,
                eef_quat_xyzw=eef_quat,
                eef_lin_vel_w=np.zeros(3),
                eef_ang_vel_w=np.zeros(3),
                sun_pos_w=sun_pos_sag,
                sun_quat_xyzw=q0_nom,
                sun_lin_vel_w=np.zeros(3),
                sun_ang_vel_w=np.zeros(3),
                local_pos0=np.asarray(l_pos_nom),
                local_quat0_xyzw=np.asarray(l_quat_nom),
                gear_half_height_m=gear_half_h,
                k_lin=k_lin,
                d_lin=d_lin,
                k_rot=k_rot,
                d_rot=d_rot,
                sun_mass_kg=sun_mass,
            )
            np.testing.assert_allclose(wrench_free_air, np.zeros(6), atol=1e-9)

    def test_contact_force_sign_convention_matches_cell_api(self) -> None:
        # Pushing wrist DOWN by 1 mm against a blocked sun gear -> sun sits +1 mm above wrist mount -> +6 N upward Fz
        q_top = np.asarray(TOP_DOWN_WRIST_QUAT_XYZW, dtype=np.float64)
        l_pos0, l_quat0 = _d6_mount.compute_d6_mount_local_frame_xyzw()
        eef_pos = np.array([0.0, 1.20, 0.25], dtype=np.float64)
        p0_w = eef_pos + _d6_mount.quat_apply_xyzw_np(q_top, np.asarray(l_pos0))
        q0_w = _d6_mount.quat_mul_xyzw_np(q_top, np.asarray(l_quat0))
        sun_pos_blocked = p0_w + np.array([0.0, 0.0, 0.001]) - np.array([0.0, 0.0, 0.008])

        wrench = _d6_mount.compute_d6_spring_wrench_np(
            eef_pos_w=eef_pos,
            eef_quat_xyzw=q_top,
            eef_lin_vel_w=np.zeros(3),
            eef_ang_vel_w=np.zeros(3),
            sun_pos_w=sun_pos_blocked,
            sun_quat_xyzw=q0_w,
            sun_lin_vel_w=np.zeros(3),
            sun_ang_vel_w=np.zeros(3),
            local_pos0=np.asarray(l_pos0),
            local_quat0_xyzw=np.asarray(l_quat0),
            gear_half_height_m=0.008,
            k_lin=np.asarray(D6_MOUNT_LIN_STIFFNESS_N_M),
            d_lin=np.asarray(D6_MOUNT_LIN_DAMPING_NS_M),
            k_rot=np.asarray(D6_MOUNT_ROT_STIFFNESS_NM_RAD),
            d_rot=np.asarray(D6_MOUNT_ROT_DAMPING_NMS_RAD),
            sun_mass_kg=0.0,
        )
        self.assertAlmostEqual(float(wrench[2]), 6.0, places=6)
        np.testing.assert_allclose(wrench[:2], [0.0, 0.0], atol=1e-9)


class TestCartesianServoActionMath(unittest.TestCase):
    def test_action_scaling_asymmetric_z(self) -> None:
        d_down, yaw_pos = _actions.scale_cartesian_action_np(np.array([1.0, -1.0, -1.0, 1.0]))
        self.assertAlmostEqual(d_down[0], 0.0015, places=9)
        self.assertAlmostEqual(d_down[1], -0.0015, places=9)
        self.assertAlmostEqual(d_down[2], -0.0020, places=9)
        self.assertAlmostEqual(yaw_pos, math.radians(4.5), places=9)

        d_up, _ = _actions.scale_cartesian_action_np(np.array([0.0, 0.0, 1.0, 0.0]))
        self.assertAlmostEqual(d_up[2], 0.0015, places=9)

    def test_force_ceiling_blocks_downward_and_into_wall_but_allows_retreat(self) -> None:
        # Axial spike (+24 N upward > 18 N ceiling) blocks downward command and adds upward backoff
        d_out, clamped = _actions.apply_force_ceiling_np(
            np.array([0.0, 0.0, -0.002]), np.array([0.0, 0.0, 24.0, 0.0, 0.0, 0.0])
        )
        self.assertTrue(clamped)
        self.assertGreater(d_out[2], 0.0)

        # Lateral spike (-12 N on X, wall pushing wrist toward -X): pushing +X into wall is blocked
        d_into, clamped_into = _actions.apply_force_ceiling_np(
            np.array([0.0015, 0.0, 0.0]), np.array([-12.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        self.assertTrue(clamped_into)
        self.assertLess(d_into[0], 0.0)

        # Retreating away from wall (-X, same direction as Fxy) is preserved + compliant backoff
        d_away, clamped_away = _actions.apply_force_ceiling_np(
            np.array([-0.0010, 0.0, 0.0]), np.array([-12.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        self.assertTrue(clamped_away)
        self.assertLess(d_away[0], -0.0010)

    def test_dls_ik_respects_servo_speed_cap(self) -> None:
        j = np.eye(6)
        dq = _actions.dls_ik_step_np(j, np.array([0.1, -0.1, 0.1, 0.0, 0.0, 0.5]), damping=0.05, max_dq_rad=0.0175)
        self.assertTrue(np.all(np.abs(dq) <= 0.0175 + 1e-12))


class TestRewardsAndCurriculum(unittest.TestCase):
    def test_pre_mesh_hover_does_not_fight_axial_engagement(self) -> None:
        spec = GEAR_KITS["130mm"]
        r_above = _rewards.compute_sun_gear_reward_components_np(
            xy_err_m=0.0,
            z_sun_bot_over_carrier_m=spec.planet_top_z_m + 0.006,
            planet_top_z_m=spec.planet_top_z_m,
            gear_height_m=spec.gear_height_m,
            carrier_slide_m=0.0,
            carrier_yaw_drift_rad=0.0,
            lateral_force_n=0.0,
            axial_force_n=0.0,
            sun_tilt_rad=0.0,
            max_planet_lift_m=0.0,
            seated_hold_steps=0,
        )
        r_seated = _rewards.compute_sun_gear_reward_components_np(
            xy_err_m=0.0,
            z_sun_bot_over_carrier_m=spec.sun_seat_z_m,
            planet_top_z_m=spec.planet_top_z_m,
            gear_height_m=spec.gear_height_m,
            carrier_slide_m=0.0,
            carrier_yaw_drift_rad=0.0,
            lateral_force_n=0.0,
            axial_force_n=4.0,
            sun_tilt_rad=0.0,
            max_planet_lift_m=0.0,
            seated_hold_steps=5,
        )
        # pre_mesh_hover saturates cleanly at 1.0 once seated (zero tug-of-war)
        self.assertAlmostEqual(r_seated["pre_mesh_hover"], 1.0, places=9)
        self.assertGreater(r_seated["pre_mesh_hover"], r_above["pre_mesh_hover"])
        self.assertAlmostEqual(r_seated["axial_engagement"], 1.0, places=6)
        self.assertEqual(r_seated["seated_hold_bonus"], 6.0)
        # Gentle 4 N carrier-pinning axial preload has zero force penalty
        self.assertEqual(r_seated["axial_force_l2"], 0.0)
        self.assertEqual(r_seated["lateral_force_l2"], 0.0)

    def test_loose_carrier_slide_and_lateral_force_penalties(self) -> None:
        spec = GEAR_KITS["140mm"]
        r_shoved = _rewards.compute_sun_gear_reward_components_np(
            xy_err_m=0.006,
            z_sun_bot_over_carrier_m=spec.planet_top_z_m,
            planet_top_z_m=spec.planet_top_z_m,
            gear_height_m=spec.gear_height_m,
            carrier_slide_m=0.0065,
            carrier_yaw_drift_rad=0.2,
            lateral_force_n=5.0,
            axial_force_n=5.0,
            sun_tilt_rad=math.radians(5.0),
            max_planet_lift_m=0.004,
            seated_hold_steps=0,
        )
        self.assertGreater(r_shoved["carrier_drift_penalty"], 1.0)
        self.assertAlmostEqual(r_shoved["lateral_force_l2"], 9.0, places=6)
        self.assertEqual(r_shoved["axial_force_l2"], 0.0)
        self.assertGreater(r_shoved["sun_tilt_and_planet_lift"], 1.0)

    def test_xy_curriculum_promote_hold_and_demote(self) -> None:
        # Promote 2 -> 3 mm when success >= 75%
        self.assertAlmostEqual(_curriculums.compute_next_xy_radius_m(0.002, 0.80), 0.003, places=9)
        # Hold steady in deadband (40%..75%)
        self.assertAlmostEqual(_curriculums.compute_next_xy_radius_m(0.004, 0.55), 0.004, places=9)
        # Demote by 0.5 mm when success <= 40%
        self.assertAlmostEqual(_curriculums.compute_next_xy_radius_m(0.005, 0.30), 0.0045, places=9)
        # Clamp within [2 mm, 8 mm]
        self.assertAlmostEqual(_curriculums.compute_next_xy_radius_m(0.008, 0.95), 0.008, places=9)
        self.assertAlmostEqual(_curriculums.compute_next_xy_radius_m(0.002, 0.10), 0.002, places=9)


if __name__ == "__main__":
    unittest.main()
