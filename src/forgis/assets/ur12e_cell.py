# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cell geometry constants and UR12e + inside-out Robotiq 2F-140 configuration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import clone

from isaaclab_assets.robots.universal_robots import UR10e_ROBOTIQ_GRIPPER_CFG

from . import FORGIS_ASSETS_DIR
from .gears import load_welded_stl

FINGERTIP_STL_PATH: Path = FORGIS_ASSETS_DIR / "gears" / "fingertip.stl"

# Cell table geometry (per-env frame: robot base at origin, +Y toward plateau, +Z up)
BASE_PLATE_SIZE: tuple[float, float, float] = (0.40, 0.40, 0.020)
BASE_PLATE_POS: tuple[float, float, float] = (0.0, 0.0, -0.010)  # top z = 0.000, bottom z = -0.020

PLATEAU_SIZE: tuple[float, float, float] = (2.00, 2.00, 0.025)
PLATEAU_TOP_Z: float = 0.005  # +5 mm above robot base; bottom flush at z = -0.020
PLATEAU_POS: tuple[float, float, float] = (0.0, 1.20, -0.0075)
GROUND_PLANE_Z: float = -0.020

TABLE_CENTER_XY: tuple[float, float] = (0.0, 1.20)
# Size-blind nominal seated TCP height over plateau: midpoint of 130/140mm (14 mm) and 150/160mm (15 mm)
NOMINAL_SUN_SEAT_TCP_Z_OVER_TABLE_M: float = 0.0145

SUN_GEAR_VIEWER_EYE: tuple[float, float, float] = (0.22, 0.96, 0.16)
SUN_GEAR_VIEWER_LOOKAT: tuple[float, float, float] = (0.0, 1.20, 0.022)

# Compliant 6-DoF D6 spring-damper mount parameters (models passive flex of pink fingertips inside Ø 22 mm bore)
D6_MOUNT_LIN_STIFFNESS_N_M: tuple[float, float, float] = (4000.0, 4000.0, 6000.0)
D6_MOUNT_LIN_DAMPING_NS_M: tuple[float, float, float] = (80.0, 80.0, 120.0)
D6_MOUNT_LIN_LIMIT_M: tuple[float, float, float] = (0.0025, 0.0025, 0.0030)

D6_MOUNT_ROT_STIFFNESS_NM_RAD: tuple[float, float, float] = (5.0, 5.0, 15.0)
D6_MOUNT_ROT_DAMPING_NMS_RAD: tuple[float, float, float] = (0.20, 0.20, 0.40)
D6_MOUNT_ROT_LIMIT_RAD: tuple[float, float, float] = (math.radians(4.0), math.radians(4.0), math.radians(8.0))

# Rim-pinch D6 mount defaults for cantilevered ring gear (stiffer roll/pitch to support 60-75 mm lever arm)
RING_D6_MOUNT_ROT_STIFFNESS_NM_RAD: tuple[float, float, float] = (15.0, 15.0, 20.0)
RING_D6_MOUNT_ROT_DAMPING_NMS_RAD: tuple[float, float, float] = (0.35, 0.35, 0.45)
RING_D6_MOUNT_ROT_LIMIT_RAD: tuple[float, float, float] = (math.radians(3.0), math.radians(3.0), math.radians(6.0))

D6_GRASP_ECC_XY_M: float = 0.0008
D6_GRASP_ECC_Z_M: float = 0.0010
D6_GRASP_ECC_TILT_RAD: float = math.radians(1.0)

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

# Top-down wrist_3_link XYZW quaternion and calibrated wrist_3 -> TCP offset along +Z
TOP_DOWN_WRIST_QUAT_XYZW: tuple[float, float, float, float] = (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0)
WRIST_TO_TCP_Z_M: float = 0.22765

# CAD pink fingertip placement in left_inner_finger local frame [m]
_FINGER4_TOP_X_M: float = 0.12305
_FINGERTIP_TOP_Z_M: float = 0.006
_FINGERTIP_INNER_X_M: float = 0.037749
_FINGERTIP_CENTER_Y_M: float = -0.0075
_CLOSED_CENTERLINE_Y_M: float = 0.0722
_FINGERTIP_COLOR_RGB: tuple[float, float, float] = (0.95, 0.20, 0.58)

# Inside-out expanding grasp angles (larger finger_joint = more closed) & inward ring-rim pinch angle
INSIDE_GRASP_INIT_JOINT_RAD: float = 0.775
INSIDE_GRASP_EXPAND_JOINT_RAD: float = 0.720
RING_PINCH_JOINT_RAD: float = 0.714

UR12E_ARM_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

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


def build_fingertip_mesh_in_finger_frame(side: Literal["left", "right"]) -> tuple[np.ndarray, np.ndarray]:
    """Load ``fingertip.stl`` and transform into ``left_inner_finger`` (or mirrored right) frame."""
    if side not in ("left", "right"):
        raise ValueError(f"Expected side='left' or 'right', got {side!r}")

    verts_raw, faces = load_welded_stl(FINGERTIP_STL_PATH)
    verts = np.empty_like(verts_raw, dtype=np.float32)
    verts[:, 0] = _FINGER4_TOP_X_M + (_FINGERTIP_TOP_Z_M - verts_raw[:, 2])
    verts[:, 1] = _CLOSED_CENTERLINE_Y_M + (_FINGERTIP_INNER_X_M - verts_raw[:, 0])
    verts[:, 2] = verts_raw[:, 1] - _FINGERTIP_CENTER_Y_M

    if side == "right":
        verts[:, 1] = -verts[:, 1]
        faces = faces[:, [0, 2, 1]].copy()
    return verts, faces


def _add_cad_pink_fingertip(stage, finger_prim_path: str, side: Literal["left", "right"]) -> None:
    """Author the CAD pink fingertip mesh collider & visual under ``finger_prim_path``."""
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    verts, faces = build_fingertip_mesh_in_finger_frame(side)
    tip_path = f"{finger_prim_path}/PinkFingertip"
    mesh = UsdGeom.Mesh.Define(stage, tip_path)
    prim = mesh.GetPrim()

    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*vmin.tolist()), Gf.Vec3f(*vmax.tolist())]))

    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set("convexDecomposition")

    decomp = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
    decomp.CreateHullVertexLimitAttr().Set(64)
    decomp.CreateMaxConvexHullsAttr().Set(16)
    decomp.CreateVoxelResolutionAttr().Set(300000)
    decomp.CreateShrinkWrapAttr().Set(True)

    pcol = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    pcol.CreateContactOffsetAttr().Set(0.0005)
    pcol.CreateRestOffsetAttr().Set(0.0)

    mat_path = f"{tip_path}/PinkMat"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*_FINGERTIP_COLOR_RGB))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)

    pmat = UsdShade.Material.Define(stage, f"{tip_path}/PhysMat")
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
    """Spawn UR12e + Robotiq 2F-140 and replace stock ``Fingertip_01`` pads with CAD pink fingertips."""
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    roots = sim_utils.find_matching_prim_paths(prim_path)
    if not roots:
        raise RuntimeError(f"No robot prims matched '{prim_path}'")
    for root in roots:
        for finger_name, side in (("left_inner_finger", "left"), ("right_inner_finger", "right")):
            finger_path = f"{root}/ee_link/{finger_name}"
            stock_tip = stage.GetPrimAtPath(f"{finger_path}/Fingertip_01")
            if not stock_tip.IsValid():
                raise RuntimeError(f"Missing stock fingertip prim: {finger_path}/Fingertip_01")
            stock_tip.SetActive(False)
            _add_cad_pink_fingertip(stage, finger_path, side)
    return prim


def build_ur12e_robotiq_2f140_cfg() -> ArticulationCfg:
    """Return an ``ArticulationCfg`` for the UR12e + inside-out Robotiq 2F-140."""
    cfg = clone(UR10e_ROBOTIQ_GRIPPER_CFG)
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.spawn.func = spawn_ur12e_inside_out_gripper
    cfg.init_state.pos = (0.0, 0.0, 0.0)
    cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)
    cfg.init_state.joint_pos = dict(UR12E_INIT_JOINT_POS)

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
