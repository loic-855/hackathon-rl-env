# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spawnable planetary gearbox collection (all 4 sizes: 130mm, 140mm, 150mm, 160mm).

Color convention (smallest to biggest):
- ``130mm`` -> **red**
- ``140mm`` -> **green**
- ``150mm`` -> **black**
- ``160mm`` -> **yellow**

All STL meshes stored under ``src/forgis/assets/data/gears/<size>/<part>.stl`` are
pre-scaled to **meters** (scale 1.0), centered in X/Y around ``(0, 0)``, with their
bottom face at ``z = 0.000 m``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import pathlib
import struct
from typing import Literal, Sequence

import numpy as np

from . import FORGIS_ASSETS_DIR

GearSize = Literal["130mm", "140mm", "150mm", "160mm"]
GearPart = Literal["carrier", "planet", "sun", "ring"]

GEAR_SIZES: tuple[GearSize, ...] = ("130mm", "140mm", "150mm", "160mm")
GEAR_PARTS: tuple[GearPart, ...] = ("carrier", "planet", "sun", "ring")

GEARS_DATA_DIR: pathlib.Path = FORGIS_ASSETS_DIR / "gears"

# Material density estimate for 3D-printed PLA/PETG gears (kg/m^3)
_GEAR_DENSITY_KG_M3: float = 1240.0


@dataclasses.dataclass(frozen=True)
class GearKitSpec:
    """Physical, geometric, and grasping specification for one planetary gearbox size."""

    size_key: GearSize
    color_name: str
    color_rgb: tuple[float, float, float]
    carrier_od_m: float
    carrier_plate_thickness_m: float
    carrier_total_height_m: float
    planet_seat_z_m: float  # plate thickness + 0.5 mm collar height
    peg_orbit_radius_m: float
    gear_od_m: float
    gear_height_m: float
    sun_teeth: int
    ring_teeth: int
    mass_carrier_kg: float
    mass_planet_kg: float
    mass_sun_kg: float
    mass_ring_kg: float
    # Robotiq 2F-140 finger_joint target angles (rad) for external pinch on the sun/planet OD
    hand_grasp_joint_rad: float
    hand_close_joint_rad: float

    @property
    def peg_local_xy(self) -> tuple[tuple[float, float], ...]:
        """Exact 4-peg centers ``(x, y)`` [m] in the carrier frame (verified from CAD STLs)."""
        r = self.peg_orbit_radius_m
        return ((r, 0.0), (0.0, r), (-r, 0.0), (0.0, -r))

    @property
    def gear_half_height_m(self) -> float:
        return 0.5 * self.gear_height_m

    @property
    def planet_top_z_m(self) -> float:
        """Height [m] of seated planet top face above carrier bottom (collar + gear height)."""
        return self.planet_seat_z_m + self.gear_height_m

    @property
    def sun_seat_z_m(self) -> float:
        """Height [m] of seated sun bottom face above carrier bottom (carrier plate top face)."""
        return self.carrier_plate_thickness_m

    @property
    def tooth_pitch_rad(self) -> float:
        """Angular pitch [rad] between adjacent sun/planet teeth (2*pi / z_S)."""
        return (2.0 * math.pi) / float(self.sun_teeth)

    def stl_path(self, part: GearPart) -> pathlib.Path:
        return GEARS_DATA_DIR / self.size_key / f"{part}.stl"

    def part_mass_kg(self, part: GearPart) -> float:
        return {
            "carrier": self.mass_carrier_kg,
            "planet": self.mass_planet_kg,
            "sun": self.mass_sun_kg,
            "ring": self.mass_ring_kg,
        }[part]


# Ordered strictly from smallest (130mm) to biggest (160mm): red, green, black, yellow.
GEAR_KITS: dict[GearSize, GearKitSpec] = {
    "130mm": GearKitSpec(
        size_key="130mm",
        color_name="red",
        color_rgb=(0.85, 0.12, 0.12),
        carrier_od_m=0.130,
        carrier_plate_thickness_m=0.006,
        carrier_total_height_m=0.0145,
        planet_seat_z_m=0.0065,
        peg_orbit_radius_m=0.038,
        gear_od_m=0.041,
        gear_height_m=0.016,
        sun_teeth=19,
        ring_teeth=57,
        mass_carrier_kg=89.47e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=10.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=10.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=48.13e-6 * _GEAR_DENSITY_KG_M3,
        hand_grasp_joint_rad=0.572,
        hand_close_joint_rad=0.620,
    ),
    "140mm": GearKitSpec(
        size_key="140mm",
        color_name="green",
        color_rgb=(0.12, 0.72, 0.22),
        carrier_od_m=0.140,
        carrier_plate_thickness_m=0.006,
        carrier_total_height_m=0.0145,
        planet_seat_z_m=0.0065,
        peg_orbit_radius_m=0.040,
        gear_od_m=0.043,
        gear_height_m=0.016,
        sun_teeth=20,
        ring_teeth=60,
        mass_carrier_kg=102.16e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=12.65e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=12.65e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=64.34e-6 * _GEAR_DENSITY_KG_M3,
        hand_grasp_joint_rad=0.562,
        hand_close_joint_rad=0.610,
    ),
    "150mm": GearKitSpec(
        size_key="150mm",
        color_name="black",
        color_rgb=(0.08, 0.08, 0.10),
        carrier_od_m=0.149,
        carrier_plate_thickness_m=0.007,
        carrier_total_height_m=0.0155,
        planet_seat_z_m=0.0075,
        peg_orbit_radius_m=0.044,
        gear_od_m=0.047,
        gear_height_m=0.016,
        sun_teeth=22,
        ring_teeth=66,
        mass_carrier_kg=131.42e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=16.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=16.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=58.91e-6 * _GEAR_DENSITY_KG_M3,
        hand_grasp_joint_rad=0.541,
        hand_close_joint_rad=0.590,
    ),
    "160mm": GearKitSpec(
        size_key="160mm",
        color_name="yellow",
        color_rgb=(0.95, 0.80, 0.08),
        carrier_od_m=0.160,
        carrier_plate_thickness_m=0.007,
        carrier_total_height_m=0.0155,
        planet_seat_z_m=0.0075,
        peg_orbit_radius_m=0.048,
        gear_od_m=0.051,
        gear_height_m=0.016,
        sun_teeth=24,
        ring_teeth=72,
        mass_carrier_kg=150.06e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=21.26e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=21.26e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=59.87e-6 * _GEAR_DENSITY_KG_M3,
        hand_grasp_joint_rad=0.521,
        hand_close_joint_rad=0.570,
    ),
}


@functools.lru_cache(maxsize=32)
def load_welded_stl(path: pathlib.Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load a binary (or ASCII) metric STL into welded ``(vertices, faces)`` arrays.

    Welding coincident triangle vertices produces a watertight indexed mesh suitable
    for both PhysX SDF cooking and Newton/MuJoCo-Warp collision meshes without any
    external dependency beyond NumPy.

    Returns:
        ``vertices`` of shape ``(V, 3)`` float32 [m] and ``faces`` of shape ``(F, 3)`` int32.
    """
    stl_path = pathlib.Path(path)
    with open(stl_path, "rb") as f:
        f.read(80)
        data = f.read()

    n_tri = struct.unpack("<I", data[:4])[0]
    if len(data) == 4 + n_tri * 50:
        dtype = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])
        tri_verts = np.frombuffer(data[4:], dtype=dtype)["v"].reshape(-1, 3)
    else:
        pts: list[list[float]] = []
        with open(stl_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("vertex"):
                    pts.append([float(x) for x in s.split()[1:4]])
        tri_verts = np.asarray(pts, dtype=np.float32)

    # Quantize to 1e-6 m (1 micron) when welding so floating-point noise doesn't split edges
    quantized = np.round(tri_verts * 1.0e6).astype(np.int64)
    _, unique_idx, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    vertices = np.ascontiguousarray(tri_verts[unique_idx], dtype=np.float32)
    faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int32)
    return vertices, faces


def spawn_gear_stl(
    prim_path: str,
    cfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn a metric gear STL as a welded in-memory USD mesh (Hydra-, Kit-, and Kitless-safe).

    Keeping only the STL file path string on ``cfg`` avoids placing NumPy vertex arrays inside
    Hydra / OmegaConf config trees while bypassing ``omni.kit.asset_converter`` at runtime.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_mesh

    vertices, faces = load_welded_stl(cfg.mesh)
    mesh_cfg = sim_utils.MeshFileCfg(
        mesh=sim_utils.MeshFileCfg.TriangleMeshCfg(vertices=vertices, faces=faces),
        scale=cfg.scale,
        rigid_props=cfg.rigid_props,
        mass_props=cfg.mass_props,
        collision_props=cfg.collision_props,
        mesh_collision_props=cfg.mesh_collision_props,
        visual_material_path=cfg.visual_material_path,
        visual_material=cfg.visual_material,
        physics_material_path=cfg.physics_material_path,
        physics_material=cfg.physics_material,
        copy_from_source=cfg.copy_from_source,
        activate_contact_sensors=cfg.activate_contact_sensors,
        visible=cfg.visible,
        semantic_tags=cfg.semantic_tags,
    )
    return spawn_from_mesh(prim_path, mesh_cfg, translation=translation, orientation=orientation, **kwargs)


def make_gear_part_cfg(
    size: GearSize,
    part: GearPart,
    prim_path: str,
    *,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    kinematic: bool = False,
    sdf_resolution: int = 160,
    contact_offset: float = 0.0005,
    static_friction: float = 0.30,
    dynamic_friction: float = 0.25,
):
    """Build a simulation-ready Isaac Lab 3.0 ``RigidObjectCfg`` for one gear part.

    Stores only the metric STL path string in ``MeshFileCfg`` (Hydra / OmegaConf compatible)
    and spawns via :func:`spawn_gear_stl` as a welded in-memory USD mesh (works in both
    Kit ``--viz kit`` and Kitless ``--viz viser``).
    """
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    spec = GEAR_KITS[size]
    stl_path_str = str(spec.stl_path(part))

    rigid_props: list[object] = [
        sim_utils.UsdPhysicsRigidBodyCfg(
            rigid_body_enabled=True,
            kinematic_enabled=kinematic,
        )
    ]
    collision_props: list[object] = [
        sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
    ]
    mesh_collision_props: list[object] = []

    try:
        from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg, PhysxSDFMeshCfg

        rigid_props.append(
            PhysxRigidBodyCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
                linear_damping=0.05,
                angular_damping=0.05,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=1,
            )
        )
        collision_props.append(PhysxCollisionCfg(contact_offset=float(contact_offset), rest_offset=0.0))
        mesh_collision_props.append(PhysxSDFMeshCfg(sdf_resolution=int(sdf_resolution)))
    except ImportError:
        mesh_collision_props.append(sim_utils.UsdPhysicsMeshCollisionCfg(approximation="convexDecomposition"))

    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.MeshFileCfg(
            func=spawn_gear_stl,
            mesh=stl_path_str,
            rigid_props=rigid_props,
            mass_props=sim_utils.MassCfg(mass=spec.part_mass_kg(part)),
            collision_props=collision_props,
            mesh_collision_props=mesh_collision_props,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=spec.color_rgb,
                roughness=0.40,
                metallic=0.05,
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=static_friction,
                dynamic_friction=dynamic_friction,
                restitution=0.0,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=rot_xyzw),
    )


def make_gear_kit_cfgs(
    size: GearSize,
    *,
    env_prefix: str = "{ENV_REGEX_NS}",
    include_ring: bool = True,
    carrier_kinematic: bool = False,
    staging_origin_xy: tuple[float, float] = (0.0, 1.20),
    staging_z: float = 0.005,
    sdf_resolution: int = 160,
    static_friction: float = 0.30,
    dynamic_friction: float = 0.25,
    carrier_static_friction: float = 0.50,
    carrier_dynamic_friction: float = 0.45,
) -> dict[str, object]:
    """Return a dict of ``RigidObjectCfg`` for one complete gear kit (carrier, 4 planets, sun, optional ring).

    Keys follow ``gear_{size}_{role}`` where ``role`` is ``carrier``, ``planet_0``..``planet_3``,
    ``sun``, and (when ``include_ring=True``) ``ring``.
    """
    spec = GEAR_KITS[size]
    sx, sy = staging_origin_xy
    cfgs: dict[str, object] = {}

    cfgs[f"gear_{size}_carrier"] = make_gear_part_cfg(
        size,
        "carrier",
        f"{env_prefix}/Gear_{size}_Carrier",
        pos=(sx, sy, staging_z),
        kinematic=carrier_kinematic,
        sdf_resolution=sdf_resolution,
        static_friction=carrier_static_friction,
        dynamic_friction=carrier_dynamic_friction,
    )
    for p_idx, (px, py) in enumerate(spec.peg_local_xy):
        cfgs[f"gear_{size}_planet_{p_idx}"] = make_gear_part_cfg(
            size,
            "planet",
            f"{env_prefix}/Gear_{size}_Planet_{p_idx}",
            pos=(sx + px, sy + py, staging_z + spec.planet_seat_z_m + 0.0005),
            sdf_resolution=sdf_resolution,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
        )
    cfgs[f"gear_{size}_sun"] = make_gear_part_cfg(
        size,
        "sun",
        f"{env_prefix}/Gear_{size}_Sun",
        pos=(sx, sy, staging_z + 0.045 - spec.gear_half_height_m),
        sdf_resolution=sdf_resolution,
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
    )
    if include_ring:
        cfgs[f"gear_{size}_ring"] = make_gear_part_cfg(
            size,
            "ring",
            f"{env_prefix}/Gear_{size}_Ring",
            pos=(sx - 0.22, sy, staging_z),
            sdf_resolution=sdf_resolution,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
        )
    return cfgs


def make_single_kit_collection_cfg(
    size: GearSize,
    *,
    env_prefix: str = "{ENV_REGEX_NS}",
    include_ring: bool = False,
    carrier_kinematic: bool = False,
    staging_origin_xy: tuple[float, float] = (0.0, 1.20),
    staging_z: float = 0.005,
    sdf_resolution: int = 160,
    static_friction: float = 0.30,
    dynamic_friction: float = 0.25,
    carrier_static_friction: float = 0.50,
    carrier_dynamic_friction: float = 0.45,
):
    """Build a ``RigidObjectCollectionCfg`` containing ONLY one compatible gear kit (no unused gears)."""
    from isaaclab.assets import RigidObjectCollectionCfg

    return RigidObjectCollectionCfg(
        rigid_objects=make_gear_kit_cfgs(
            size,
            env_prefix=env_prefix,
            include_ring=include_ring,
            carrier_kinematic=carrier_kinematic,
            staging_origin_xy=staging_origin_xy,
            staging_z=staging_z,
            sdf_resolution=sdf_resolution,
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            carrier_static_friction=carrier_static_friction,
            carrier_dynamic_friction=carrier_dynamic_friction,
        )
    )


def make_gear_collection_cfg(
    sizes: Sequence[GearSize] = GEAR_SIZES,
    *,
    env_prefix: str = "{ENV_REGEX_NS}",
    include_ring: bool = True,
    carrier_kinematic: bool = False,
    staging_z: float = -0.020,
    sdf_resolution: int = 128,
):
    """Build an Isaac Lab 3.0 ``RigidObjectCollectionCfg`` containing all requested gear sizes.

    Each kit is spaced along ``-Y`` behind the robot base on the ground plane at ``staging_z``
    so the entire collection (red 130mm, green 140mm, black 150mm, yellow 160mm) can be spawned
    in one shot and moved into the workspace by a scene setter.
    """
    from isaaclab.assets import RigidObjectCollectionCfg

    rigid_objects: dict[str, object] = {}
    for idx, size in enumerate(sizes):
        staging_y = -0.80 - 0.28 * idx
        rigid_objects.update(
            make_gear_kit_cfgs(
                size,
                env_prefix=env_prefix,
                include_ring=include_ring,
                carrier_kinematic=carrier_kinematic,
                staging_origin_xy=(0.0, staging_y),
                staging_z=staging_z,
                sdf_resolution=sdf_resolution,
            )
        )
    return RigidObjectCollectionCfg(rigid_objects=rigid_objects)


def compute_sun_gear_scene_layout(
    *,
    kit_size: GearSize,
    table_center_xy: tuple[float, float],
    table_top_z: float,
    tcp_height_over_table: float = 0.045,
    carrier_offset_xy: tuple[float, float] = (0.0, 0.0),
    carrier_yaw_rad: float = 0.0,
    planet_yaws_rad: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    sun_yaw_rad: float = 0.0,
    planet_settle_clearance_m: float = 0.0002,
) -> dict[str, object]:
    """Pure-Python geometric calculation of all poses in the sun-gear insertion scene."""
    import math

    spec = GEAR_KITS[kit_size]
    tcp_pos = (
        table_center_xy[0],
        table_center_xy[1],
        table_top_z + tcp_height_over_table,
    )
    carrier_pos = (
        table_center_xy[0] + carrier_offset_xy[0],
        table_center_xy[1] + carrier_offset_xy[1],
        table_top_z,
    )
    cos_y, sin_y = math.cos(carrier_yaw_rad), math.sin(carrier_yaw_rad)
    planet_poses: list[tuple[tuple[float, float, float], float]] = []
    for (px, py), p_yaw in zip(spec.peg_local_xy, planet_yaws_rad):
        wx = carrier_pos[0] + cos_y * px - sin_y * py
        wy = carrier_pos[1] + sin_y * px + cos_y * py
        wz = carrier_pos[2] + spec.planet_seat_z_m + planet_settle_clearance_m
        planet_poses.append(((wx, wy, wz), p_yaw))

    # Sun gear middle sits directly at the TCP -> root bottom is half a gear height lower
    sun_pos = (
        tcp_pos[0],
        tcp_pos[1],
        tcp_pos[2] - spec.gear_half_height_m,
    )
    return {
        "kit_size": kit_size,
        "tcp_pos": tcp_pos,
        "carrier_pos": carrier_pos,
        "carrier_yaw_rad": carrier_yaw_rad,
        "planet_poses": planet_poses,
        "sun_pos": sun_pos,
        "sun_yaw_rad": sun_yaw_rad,
    }
