# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry constants and robot configuration for the Forgis UR12e + Robotiq 2F-140 cell.

Coordinate convention (per-environment frame, right-handed, Z-up, units in meters):
- Origin ``(0, 0, 0)``: center of the UR12e robot base (bottom mounting face).
- ``+X``: lateral axis.
- ``+Y``: forward direction toward the 2m x 2m worktable (plateau).
- ``+Z``: upward.

Geometry:
- Base plate (square): ``0.40 m x 0.40 m x 0.020 m`` (20 mm thick), centered under the robot
  with top surface at ``z = 0.000 m`` and bottom surface at ``z = -0.020 m`` -> center ``(0.0, 0.0, -0.010)``.
- Plateau (+Y table): ``2.00 m x 2.00 m x 0.025 m``, centered in X (``x in [-1.0, +1.0]``),
  starting at the +Y edge of the base square (``y in [+0.20, +2.20]`` -> ``center_y = 1.20 m``),
  with top surface at ``z = +0.005 m`` (+5 mm above robot base) and bottom flush at ``z = -0.020 m``
  -> center ``(0.0, 1.20, -0.0075)``.
- Ground plane: flush underneath both plates at ``z = -0.020 m``.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Pure-Python geometric constants (importable offline without Isaac Sim)
# ---------------------------------------------------------------------------

ROBOT_BASE_POS: tuple[float, float, float] = (0.0, 0.0, 0.0)
ROBOT_BASE_ROT_XYZW: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

BASE_PLATE_SIZE: tuple[float, float, float] = (0.40, 0.40, 0.020)
BASE_PLATE_TOP_Z: float = 0.000
BASE_PLATE_BOTTOM_Z: float = BASE_PLATE_TOP_Z - BASE_PLATE_SIZE[2]  # -0.020 m
BASE_PLATE_POS: tuple[float, float, float] = (
    0.0,
    0.0,
    BASE_PLATE_TOP_Z - 0.5 * BASE_PLATE_SIZE[2],  # -0.010 m
)

PLATEAU_SIZE: tuple[float, float, float] = (2.00, 2.00, 0.025)
PLATEAU_TOP_Z: float = 0.005  # +5 mm above robot base (z = 0.0)
PLATEAU_BOTTOM_Z: float = PLATEAU_TOP_Z - PLATEAU_SIZE[2]  # -0.020 m (flush with base plate)
PLATEAU_Y_MIN: float = 0.5 * BASE_PLATE_SIZE[1]  # +0.200 m (adjacent to base plate +Y edge)
PLATEAU_Y_MAX: float = PLATEAU_Y_MIN + PLATEAU_SIZE[1]  # +2.200 m
PLATEAU_POS: tuple[float, float, float] = (
    0.0,
    PLATEAU_Y_MIN + 0.5 * PLATEAU_SIZE[1],  # +1.200 m
    PLATEAU_TOP_Z - 0.5 * PLATEAU_SIZE[2],  # -0.0075 m
)

GROUND_PLANE_Z: float = min(BASE_PLATE_BOTTOM_Z, PLATEAU_BOTTOM_Z)  # -0.020 m

# Default sun-gear insertion scene targets (table center, TCP 45 mm over table)
TABLE_CENTER_XY: tuple[float, float] = (PLATEAU_POS[0], PLATEAU_POS[1])  # (0.0, 1.20)
TCP_HEIGHT_OVER_TABLE_M: float = 0.045  # 45 mm above plateau top
TCP_TARGET_POS: tuple[float, float, float] = (
    TABLE_CENTER_XY[0],
    TABLE_CENTER_XY[1],
    PLATEAU_TOP_Z + TCP_HEIGHT_OVER_TABLE_M,  # +0.050 m
)
CARRIER_XY_RADIUS_M: float = 0.010  # 10 mm radius disk under TCP

# Top-down wrist_3_link orientation quaternion [x, y, z, w] for UR10e/UR12e + Robotiq 2F-140
TOP_DOWN_WRIST_QUAT_XYZW: tuple[float, float, float, float] = (
    math.sqrt(0.5),
    math.sqrt(0.5),
    0.0,
    0.0,
)
# Measured wrist_3_link -> Robotiq 2F-140 rubber pad grasp center (TCP) along wrist_3_link +Z [m].
# (In Isaac Sim 6.2 Robotiq_2F_140_physics_edit.usd, pad spans z in [0.146, 0.232] m in wrist_3_link frame;
# z = 0.215 m places the 16 mm sun gear squarely in the rubber pad, with fingertips at z = 0.232 m
# clearing seated planets by ~5 mm when TCP is 45 mm over the table.)
WRIST_TO_TCP_Z_M: float = 0.215
FALLBACK_WRIST_TO_TCP_Z_M: float = WRIST_TO_TCP_Z_M

UR12E_ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Elbow-up seed posture near the +Y table center (0.0, 1.20, 0.050) pointing straight down,
# so reset-time differential IK converges quickly and stays elbow-up above the plateau.
UR12E_INIT_JOINT_POS: dict[str, float] = {
    "shoulder_pan_joint": 1.425,
    "shoulder_lift_joint": -0.60,
    "elbow_joint": 0.85,
    "wrist_1_joint": -1.8208,
    "wrist_2_joint": -0.5 * math.pi,
    "wrist_3_joint": 0.0,
    "finger_joint": 0.55,
    ".*_inner_finger_joint": -0.55,
    ".*_inner_finger_pad_joint": 0.55,
    ".*_outer_.*_joint": 0.0,
}


def build_ur12e_robotiq_2f140_cfg():
    """Return an Isaac Lab 3.0 ``ArticulationCfg`` for the UR12e + Robotiq 2F-140.

    Note:
        Universal Robots rebranded the 12.5 kg UR10e as UR12e with identical dimensions,
        1300 mm reach, Ø190 mm base, and DH parameters, so this clones Isaac Lab's official
        ``UR10e_ROBOTIQ_GRIPPER_CFG`` (which selects the ``Robotiq_2f_140`` USD variant).
    """
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.utils import clone

    from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_GRIPPER_CFG

    cfg = clone(UR10e_ROBOTIQ_GRIPPER_CFG)
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.init_state.pos = ROBOT_BASE_POS
    cfg.init_state.rot = ROBOT_BASE_ROT_XYZW
    cfg.init_state.joint_pos = dict(UR12E_INIT_JOINT_POS)

    # Strengthen inner finger compliance/stiffness for stable gear holding (matches NVIDIA UR10e 2F-140 gear task)
    cfg.actuators["gripper_finger"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_inner_finger_joint"],
        joint_effort_limit=10.0,
        joint_velocity_limit=10.0,
        stiffness=10.0,
        damping=0.05,
        friction=0.0,
        armature=0.0,
    )
    return cfg
