# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Paths and configurations for project-owned assets."""

from pathlib import Path

FORGIS_ASSETS_DIR = Path(__file__).resolve().parent / "data"
"""Path to project-owned asset data."""

from .gears import (  # noqa: E402, F401
    GEAR_KITS,
    GEAR_PARTS,
    GEAR_SIZES,
    GEARS_DATA_DIR,
    GearKitSpec,
    load_welded_stl,
    make_gear_collection_cfg,
    make_gear_kit_cfgs,
    make_gear_part_cfg,
    make_single_kit_collection_cfg,
)
from .ur12e_cell import (  # noqa: E402, F401
    BASE_PLATE_POS,
    BASE_PLATE_SIZE,
    CARRIER_XY_RADIUS_M,
    FINGER4_BOTTOM_TO_TCP_Z_M,
    FINGER4_BOTTOM_X_M,
    FINGERTIP_STL_PATH,
    GROUND_PLANE_Z,
    INSIDE_GRASP_EXPAND_JOINT_RAD,
    INSIDE_GRASP_INIT_JOINT_RAD,
    PLATEAU_POS,
    PLATEAU_SIZE,
    PLATEAU_TOP_Z,
    TABLE_CENTER_XY,
    TCP_HEIGHT_OVER_TABLE_M,
    TCP_TARGET_POS,
    TCP_X_IN_FINGER_M,
    UR12E_ARM_JOINT_NAMES,
    WRIST_TO_TCP_Z_M,
    build_fingertip_mesh_in_finger_frame,
    build_ur12e_robotiq_2f140_cfg,
    spawn_ur12e_inside_out_gripper,
)
