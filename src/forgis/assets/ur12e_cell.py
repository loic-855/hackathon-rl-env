# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Geometry constants and UR12e + Robotiq 2F-140 (mirrored CAD pink fingertips) configuration.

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
- Inside-out CAD pink fingertips: stock Robotiq 2F-140 ``Fingertip_01`` pads are deactivated at
  spawn and replaced on both ``left_inner_finger`` and ``right_inner_finger`` by the real CAD
  fingertip converted from ``data/gears/fingertip.step`` -> ``data/gears/fingertip.stl`` (mirrored
  across the gripper centerline for the right finger with flipped triangle winding so outward
  normals are preserved). Mounted flush with ``Finger4_01`` top (``x = 123.05 mm``), the distal
  tip sits at ``x = 207.79 mm`` (within ``0.25 mm`` of stock ``Fingertip_01``), and the real-robot
  TCP sits **51.0 mm** below ``Finger4_01`` bottom (``151.04 + 51.0 = 202.04 mm`` in inner-finger
  frame, ``WRIST_TO_TCP_Z_M = 0.22765 m`` along ``wrist_3_link +Z``).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np

# ---------------------------------------------------------------------------
# Pure-Python geometric constants (importable offline without Isaac Sim)
# ---------------------------------------------------------------------------

FINGERTIP_STL_PATH: Path = Path(__file__).resolve().parent / "data" / "gears" / "fingertip.stl"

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

# Default sun-gear insertion scene targets (table center, TCP 45 mm nominal / 3-8 mm sun hover above planets)
TABLE_CENTER_XY: tuple[float, float] = (PLATEAU_POS[0], PLATEAU_POS[1])  # (0.0, 1.20)
TCP_HEIGHT_OVER_TABLE_M: float = 0.045  # Legacy nominal height (45 mm above plateau top)
TCP_TARGET_POS: tuple[float, float, float] = (
    TABLE_CENTER_XY[0],
    TABLE_CENTER_XY[1],
    PLATEAU_TOP_Z + TCP_HEIGHT_OVER_TABLE_M,  # +0.050 m
)
CARRIER_XY_RADIUS_M: float = 0.010  # 10 mm radius disk (curriculum operates inside 2 -> 8 mm)

# Size-blind universal seated TCP reference height above plateau top [m]:
# Midpoint between 130/140mm (6 mm plate + 8 mm half-gear = 14.0 mm) and 150/160mm (7 + 8 = 15.0 mm).
NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M: float = 0.0145

# Close-up meshing camera preset (frames carrier + 4 planets + sun teeth at table center)
SUN_GEAR_VIEWER_EYE: tuple[float, float, float] = (0.22, 0.96, 0.16)
SUN_GEAR_VIEWER_LOOKAT: tuple[float, float, float] = (0.0, 1.20, 0.022)

# Compliant 6-DoF D6 spring-damper parameters modeling the passive flex of 3D-printed pink fingertips
# expanded at 80 N inside the Ø 22 mm central sun-gear bore (stiffness, damping, symmetric hard limit).
D6_MOUNT_LIN_STIFFNESS_N_M: tuple[float, float, float] = (4000.0, 4000.0, 6000.0)
D6_MOUNT_LIN_DAMPING_NS_M: tuple[float, float, float] = (80.0, 80.0, 120.0)
D6_MOUNT_LIN_LIMIT_M: tuple[float, float, float] = (0.0025, 0.0025, 0.0030)

D6_MOUNT_ROT_STIFFNESS_NM_RAD: tuple[float, float, float] = (5.0, 5.0, 15.0)
D6_MOUNT_ROT_DAMPING_NMS_RAD: tuple[float, float, float] = (0.20, 0.20, 0.40)
D6_MOUNT_ROT_LIMIT_RAD: tuple[float, float, float] = (
    math.radians(4.0),
    math.radians(4.0),
    math.radians(8.0),
)

# Static per-env grasp eccentricity / tilt sampling bounds applied to D6 mount once at startup
D6_GRASP_ECC_XY_M: float = 0.0008  # ±0.8 mm lateral bore grasp offset
D6_GRASP_ECC_Z_M: float = 0.0010  # ±1.0 mm axial bore grasp offset
D6_GRASP_ECC_TILT_RAD: float = math.radians(1.0)  # ±1.0 deg roll/pitch grasp tilt

# Gripper finger link names whose collisions against the held sun gear are filtered when D6 mount is active
ROBOTIQ_FINGER_LINK_NAMES: tuple[str, ...] = (
    "left_inner_finger",
    "right_inner_finger",
    "left_inner_finger_pad",
    "right_inner_finger_pad",
    "left_inner_knuckle",
    "right_inner_knuckle",
    "left_outer_finger",
    "right_outer_finger",
    "left_outer_knuckle",
    "right_outer_knuckle",
    "robotiq_arg2f_base_link",
)

# Top-down wrist_3_link orientation quaternion [x, y, z, w] for UR10e/UR12e + Robotiq 2F-140
TOP_DOWN_WRIST_QUAT_XYZW: tuple[float, float, float, float] = (
    math.sqrt(0.5),
    math.sqrt(0.5),
    0.0,
    0.0,
)

# Real CAD pink fingertip mount constants in ``left_inner_finger`` local frame [m]:
# In ``left_inner_finger`` local frame (+X = downward along gripper Z, +Y = outward, Z = width):
# - ``Finger4_01`` spans x in [0.12305, 0.15104] m (top = 123.05 mm, bottom = 151.04 mm).
# - Real-robot TCP sits 51.0 mm below ``Finger4_01`` bottom -> x_TCP = 0.20204 m.
# - ``fingertip.step`` / ``fingertip.stl`` (metric) has top face at z = +0.006 m, inner centerline
#   edge at x = +0.037749 m, width symmetry plane at y = -0.0075 m, and distal tip at z = -0.078738 m.
# - Mounting top face flush with ``Finger4_01`` top puts the distal tip at x = 0.20779 m (5.75 mm
#   below TCP, matching stock ``Fingertip_01`` tip 0.20754 m within 0.25 mm) and keeps the tips
#   2.25 mm above the bottom of a 16 mm sun gear centered at TCP while fitting cleanly inside the
#   Ø 22.00 mm cylindrical bore (max closed diameter 21.06 mm at top of cylindrical bore).
FINGER4_TOP_X_M: float = 0.12305
FINGER4_BOTTOM_X_M: float = 0.15104
FINGER4_BOTTOM_TO_TCP_Z_M: float = 0.051  # Exact real-robot Finger4 bottom -> TCP distance (51 mm)
TCP_X_IN_FINGER_M: float = FINGER4_BOTTOM_X_M + FINGER4_BOTTOM_TO_TCP_Z_M  # 0.20204 m

FINGERTIP_TOP_Z_M: float = 0.006
FINGERTIP_INNER_X_M: float = 0.037749
FINGERTIP_CENTER_Y_M: float = -0.0075
CLOSED_CENTERLINE_Y_M: float = 0.0722
FINGERTIP_COLOR_RGB: tuple[float, float, float] = (0.95, 0.20, 0.58)

# Measured wrist_3_link -> TCP along wrist_3_link +Z [m] at bore-grasping finger angles (q ~ 0.72-0.78):
# Finger4_01 bottom sits at z_in_w3 = 0.17665 m; TCP is +51.00 mm below -> 0.22765 m.
WRIST_TO_TCP_Z_M: float = 0.22765
FALLBACK_WRIST_TO_TCP_Z_M: float = WRIST_TO_TCP_Z_M

# Universal inside-out expanding grasp joint angles [rad] for the uniform Ø 22.00 mm central bore
# across all 4 gear sizes (130mm, 140mm, 150mm, 160mm) with the real CAD tapered pink fingertips.
# Note: on Robotiq 2F-140, LARGER finger_joint = MORE CLOSED, SMALLER finger_joint = MORE OPEN.
# Therefore expanding outward pushes from INSIDE_GRASP_INIT_JOINT_RAD -> INSIDE_GRASP_EXPAND_JOINT_RAD.
INSIDE_GRASP_INIT_JOINT_RAD: float = 0.775
INSIDE_GRASP_EXPAND_JOINT_RAD: float = 0.720

UR12E_ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Elbow-up seed posture near the +Y table center (0.0, 1.20, 0.050) pointing straight down,
# with CAD pink fingertips pre-closed to fit inside the Ø 22 mm central bore.
UR12E_INIT_JOINT_POS: dict[str, float] = {
    "shoulder_pan_joint": 1.425,
    "shoulder_lift_joint": -0.60,
    "elbow_joint": 0.85,
    "wrist_1_joint": -1.8208,
    "wrist_2_joint": -0.5 * math.pi,
    "wrist_3_joint": 0.0,
    "finger_joint": INSIDE_GRASP_INIT_JOINT_RAD,
    ".*_inner_finger_joint": -INSIDE_GRASP_INIT_JOINT_RAD,
    ".*_inner_finger_pad_joint": INSIDE_GRASP_INIT_JOINT_RAD,
    ".*_outer_.*_joint": 0.0,
}


def build_fingertip_mesh_in_finger_frame(
    side: Literal["left", "right"] = "left",
    stl_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ``fingertip.stl`` and place it in ``left_inner_finger`` or mirrored ``right_inner_finger`` frame.

    The raw metric STL (exported from ``fingertip.step``) is mapped with a proper right-handed
    rotation (``det = +1``) into ``left_inner_finger`` local coordinates:
        ``x_f = FINGER4_TOP_X_M + (FINGERTIP_TOP_Z_M - z_step)``
        ``y_f = CLOSED_CENTERLINE_Y_M + (FINGERTIP_INNER_X_M - x_step)``
        ``z_f = y_step - FINGERTIP_CENTER_Y_M``
    For ``side == "right"``, vertices are mirrored across ``y_f = 0`` (``y_f -> -y_f``) and triangle
    winding is flipped (``faces[:, [0, 2, 1]]``) so all surface normals remain strictly outward.
    """
    if side not in ("left", "right"):
        raise ValueError(f"Expected side='left' or 'right', got {side!r}")

    from .gears import load_welded_stl

    verts_raw, faces = load_welded_stl(stl_path or FINGERTIP_STL_PATH)
    verts = np.empty_like(verts_raw, dtype=np.float32)
    verts[:, 0] = FINGER4_TOP_X_M + (FINGERTIP_TOP_Z_M - verts_raw[:, 2])
    verts[:, 1] = CLOSED_CENTERLINE_Y_M + (FINGERTIP_INNER_X_M - verts_raw[:, 0])
    verts[:, 2] = verts_raw[:, 1] - FINGERTIP_CENTER_Y_M

    if side == "right":
        verts[:, 1] = -verts[:, 1]
        faces = faces[:, [0, 2, 1]].copy()

    return verts, faces


def _add_cad_pink_fingertip(stage, finger_prim_path: str, side: Literal["left", "right"]) -> None:
    """Author the real CAD pink fingertip mesh collider & visual on ``left/right_inner_finger``."""
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    verts, faces = build_fingertip_mesh_in_finger_frame(side=side)
    tip_path = f"{finger_prim_path}/PinkFingertip"
    mesh = UsdGeom.Mesh.Define(stage, tip_path)
    prim = mesh.GetPrim()

    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * int(len(faces))))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    mesh.CreateExtentAttr(
        Vt.Vec3fArray([Gf.Vec3f(float(vmin[0]), float(vmin[1]), float(vmin[2])), Gf.Vec3f(float(vmax[0]), float(vmax[1]), float(vmax[2]))])
    )

    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
    mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
    mesh_col.CreateApproximationAttr().Set("convexDecomposition")

    decomp_api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
    decomp_api.CreateHullVertexLimitAttr().Set(64)
    decomp_api.CreateMaxConvexHullsAttr().Set(16)
    decomp_api.CreateVoxelResolutionAttr().Set(300000)
    decomp_api.CreateShrinkWrapAttr().Set(True)

    physx_col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    physx_col.CreateContactOffsetAttr().Set(0.0005)
    physx_col.CreateRestOffsetAttr().Set(0.0)

    # Visual pink material (matches real cell 3D-printed pink fingertips)
    mat_path = f"{tip_path}/PinkMat"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*FINGERTIP_COLOR_RGB))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    # High-friction physics material for secure inside-out bore gripping
    pmat_path = f"{tip_path}/PhysMat"
    pmat = UsdShade.Material.Define(stage, pmat_path)
    pm_api = UsdPhysics.MaterialAPI.Apply(pmat.GetPrim())
    pm_api.CreateStaticFrictionAttr().Set(1.5)
    pm_api.CreateDynamicFrictionAttr().Set(1.2)
    pm_api.CreateRestitutionAttr().Set(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(pmat, UsdShade.Tokens.weakerThanDescendants, "physics")


def spawn_ur12e_inside_out_gripper(
    prim_path: str,
    cfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn the UR12e + Robotiq 2F-140 and swap stock pads for mirrored CAD pink fingertips."""
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    for matched_root in sim_utils.find_matching_prim_paths(prim_path):
        for finger_name, side in (("left_inner_finger", "left"), ("right_inner_finger", "right")):
            finger_path = f"{matched_root}/ee_link/{finger_name}"
            stock_tip = stage.GetPrimAtPath(f"{finger_path}/Fingertip_01")
            if stock_tip and stock_tip.IsValid():
                stock_tip.SetActive(False)
            _add_cad_pink_fingertip(stage, finger_path, side)
    return prim


def build_ur12e_robotiq_2f140_cfg():
    """Return an Isaac Lab 3.0 ``ArticulationCfg`` for the UR12e + inside-out Robotiq 2F-140.

    Note:
        Universal Robots rebranded the 12.5 kg UR10e as UR12e with identical dimensions,
        1300 mm reach, Ø190 mm base, and DH parameters, so this clones Isaac Lab's official
        ``UR10e_ROBOTIQ_GRIPPER_CFG`` (``Gripper="Robotiq_2f_140"``) and equips it with
        slim pink inside-out fingertips that fit cleanly inside the Ø 22 mm central gear bore.
    """
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.utils import clone

    from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_GRIPPER_CFG

    cfg = clone(UR10e_ROBOTIQ_GRIPPER_CFG)
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.spawn.func = spawn_ur12e_inside_out_gripper
    cfg.init_state.pos = ROBOT_BASE_POS
    cfg.init_state.rot = ROBOT_BASE_ROT_XYZW
    cfg.init_state.joint_pos = dict(UR12E_INIT_JOINT_POS)

    # Tuned inside-out expanding drive & parallel inner-finger stiffness (verified in Isaac Sim 6.2)
    cfg.actuators["gripper_drive"] = ImplicitActuatorCfg(
        joint_names_expr=["finger_joint"],
        joint_effort_limit=10.0,
        joint_velocity_limit=1.0,
        stiffness=15.0,
        damping=1.0,
        friction=0.0,
        armature=0.0,
    )
    cfg.actuators["gripper_finger"] = ImplicitActuatorCfg(
        joint_names_expr=[".*_inner_finger_joint"],
        joint_effort_limit=10.0,
        joint_velocity_limit=10.0,
        stiffness=15.0,
        damping=0.5,
        friction=0.0,
        armature=0.0,
    )
    return cfg
