# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Planetary gear kit specs (130mm-160mm) and Hydra-safe welded STL spawner."""

from __future__ import annotations

import dataclasses
import functools
import math
import pathlib
import struct
from typing import Literal

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg, PhysxSDFMeshCfg

from . import FORGIS_ASSETS_DIR

GearSize = Literal["130mm", "140mm", "150mm", "160mm"]
GearPart = Literal["carrier", "planet", "sun", "ring"]

GEAR_SIZES: tuple[GearSize, ...] = ("130mm", "140mm", "150mm", "160mm")
GEARS_DATA_DIR: pathlib.Path = FORGIS_ASSETS_DIR / "gears"
_GEAR_DENSITY_KG_M3: float = 1240.0
_STL_TRI_DTYPE = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("a", "<u2")])


@dataclasses.dataclass(frozen=True)
class GearKitSpec:
    """Physical and geometric specification for one planetary gearbox size."""

    size_key: GearSize
    color_rgb: tuple[float, float, float]
    plate_thickness_m: float
    planet_seat_z_m: float
    peg_orbit_radius_m: float
    gear_height_m: float
    sun_teeth: int
    ring_teeth: int
    ring_outer_radius_m: float
    ring_tip_radius_m: float
    sun_tip_phase_rad: float
    ring_tip_phase_rad: float
    mass_carrier_kg: float
    mass_planet_kg: float
    mass_sun_kg: float
    mass_ring_kg: float

    @property
    def peg_local_xy(self) -> tuple[tuple[float, float], ...]:
        r = self.peg_orbit_radius_m
        return ((r, 0.0), (0.0, r), (-r, 0.0), (0.0, -r))

    @property
    def gear_half_height_m(self) -> float:
        return 0.5 * self.gear_height_m

    @property
    def planet_top_z_m(self) -> float:
        return self.planet_seat_z_m + self.gear_height_m

    @property
    def tooth_pitch_rad(self) -> float:
        return (2.0 * math.pi) / float(self.sun_teeth)

    @property
    def ring_tooth_pitch_rad(self) -> float:
        return (2.0 * math.pi) / float(self.ring_teeth)

    @property
    def ring_grasp_radius_m(self) -> float:
        """Radial midpoint [m] of the ring gear rim wall (between internal tips and OD)."""
        return 0.5 * (self.ring_outer_radius_m + self.ring_tip_radius_m)

    def stl_path(self, part: GearPart) -> pathlib.Path:
        return GEARS_DATA_DIR / self.size_key / f"{part}.stl"

    def part_mass_kg(self, part: GearPart) -> float:
        return {
            "carrier": self.mass_carrier_kg,
            "planet": self.mass_planet_kg,
            "sun": self.mass_sun_kg,
            "ring": self.mass_ring_kg,
        }[part]


# Smallest to biggest: red 130mm, green 140mm, black 150mm, yellow 160mm.
GEAR_KITS: dict[GearSize, GearKitSpec] = {
    "130mm": GearKitSpec(
        size_key="130mm",
        color_rgb=(0.85, 0.12, 0.12),
        plate_thickness_m=0.006,
        planet_seat_z_m=0.0065,
        peg_orbit_radius_m=0.038,
        gear_height_m=0.016,
        sun_teeth=19,
        ring_teeth=57,
        ring_outer_radius_m=0.065,
        ring_tip_radius_m=0.055,
        sun_tip_phase_rad=-0.08267,
        ring_tip_phase_rad=-0.02756,
        mass_carrier_kg=89.47e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=10.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=10.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=48.13e-6 * _GEAR_DENSITY_KG_M3,
    ),
    "140mm": GearKitSpec(
        size_key="140mm",
        color_rgb=(0.12, 0.72, 0.22),
        plate_thickness_m=0.006,
        planet_seat_z_m=0.0065,
        peg_orbit_radius_m=0.040,
        gear_height_m=0.016,
        sun_teeth=20,
        ring_teeth=60,
        ring_outer_radius_m=0.070,
        ring_tip_radius_m=0.058,
        sun_tip_phase_rad=0.0,
        ring_tip_phase_rad=0.05236,
        mass_carrier_kg=102.16e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=12.65e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=12.65e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=64.34e-6 * _GEAR_DENSITY_KG_M3,
    ),
    "150mm": GearKitSpec(
        size_key="150mm",
        color_rgb=(0.08, 0.08, 0.10),
        plate_thickness_m=0.007,
        planet_seat_z_m=0.0075,
        peg_orbit_radius_m=0.044,
        gear_height_m=0.016,
        sun_teeth=22,
        ring_teeth=66,
        ring_outer_radius_m=0.0745,
        ring_tip_radius_m=0.064,
        sun_tip_phase_rad=0.14280,
        ring_tip_phase_rad=0.0,
        mass_carrier_kg=131.42e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=16.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=16.75e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=58.91e-6 * _GEAR_DENSITY_KG_M3,
    ),
    "160mm": GearKitSpec(
        size_key="160mm",
        color_rgb=(0.95, 0.80, 0.08),
        plate_thickness_m=0.007,
        planet_seat_z_m=0.0075,
        peg_orbit_radius_m=0.048,
        gear_height_m=0.016,
        sun_teeth=24,
        ring_teeth=72,
        ring_outer_radius_m=0.080,
        ring_tip_radius_m=0.070,
        sun_tip_phase_rad=0.0,
        ring_tip_phase_rad=0.04363,
        mass_carrier_kg=150.06e-6 * _GEAR_DENSITY_KG_M3,
        mass_planet_kg=21.26e-6 * _GEAR_DENSITY_KG_M3,
        mass_sun_kg=21.26e-6 * _GEAR_DENSITY_KG_M3,
        mass_ring_kg=59.87e-6 * _GEAR_DENSITY_KG_M3,
    ),
}


@functools.lru_cache(maxsize=32)
def load_welded_stl(path: pathlib.Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load a binary metric STL into welded ``(vertices (V, 3) float32, faces (F, 3) int32)``."""
    stl_path = pathlib.Path(path)
    data = stl_path.read_bytes()[80:]
    n_tri = struct.unpack("<I", data[:4])[0]
    if len(data) != 4 + n_tri * 50:
        raise ValueError(f"Expected binary STL ({4 + n_tri * 50} bytes), got {len(data)} bytes: {stl_path}")

    tri_verts = np.frombuffer(data[4:], dtype=_STL_TRI_DTYPE)["v"].reshape(-1, 3)
    quantized = np.round(tri_verts * 1.0e6).astype(np.int64)
    _, unique_idx, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    return (
        np.ascontiguousarray(tri_verts[unique_idx], dtype=np.float32),
        np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int32),
    )


def spawn_gear_stl(
    prim_path: str,
    cfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn a metric gear STL as a welded in-memory USD mesh (keeps cfg Hydra-safe)."""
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
    pos: tuple[float, float, float],
    static_friction: float = 0.30,
    dynamic_friction: float = 0.25,
    sdf_resolution: int = 128,
    contact_offset: float = 0.00015,
) -> RigidObjectCfg:
    """Build a PhysX SDF ``RigidObjectCfg`` for one gear part."""
    spec = GEAR_KITS[size]
    return RigidObjectCfg(
        prim_path=prim_path,
        spawn=sim_utils.MeshFileCfg(
            func=spawn_gear_stl,
            mesh=str(spec.stl_path(part)),
            rigid_props=[
                sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=False),
                PhysxRigidBodyCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=5.0,
                    linear_damping=0.05,
                    angular_damping=0.05,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                ),
            ],
            mass_props=sim_utils.MassCfg(mass=spec.part_mass_kg(part)),
            collision_props=[
                sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                PhysxCollisionCfg(contact_offset=contact_offset, rest_offset=0.0),
            ],
            mesh_collision_props=[PhysxSDFMeshCfg(sdf_resolution=sdf_resolution)],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=spec.color_rgb, roughness=0.40, metallic=0.05),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=static_friction, dynamic_friction=dynamic_friction, restitution=0.0
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos, rot=(0.0, 0.0, 0.0, 1.0)),
    )


def make_kit_collection_cfg(
    size: GearSize,
    *,
    staging_xy: tuple[float, float],
    staging_z: float,
    include_ring: bool = False,
) -> RigidObjectCollectionCfg:
    """Build a ``RigidObjectCollectionCfg`` for one compatible kit (loose carrier, 4 planets, sun, optional ring)."""
    spec = GEAR_KITS[size]
    sx, sy = staging_xy
    objects: dict[str, RigidObjectCfg] = {
        f"gear_{size}_carrier": make_gear_part_cfg(
            size,
            "carrier",
            f"{{ENV_REGEX_NS}}/Gear_{size}_Carrier",
            pos=(sx, sy, staging_z),
            static_friction=0.50,
            dynamic_friction=0.45,
            sdf_resolution=64,
        ),
    }
    for k, (px, py) in enumerate(spec.peg_local_xy):
        objects[f"gear_{size}_planet_{k}"] = make_gear_part_cfg(
            size,
            "planet",
            f"{{ENV_REGEX_NS}}/Gear_{size}_Planet_{k}",
            pos=(sx + px, sy + py, staging_z + spec.planet_seat_z_m + 0.0005),
        )
    sun_cfg = make_gear_part_cfg(
        size,
        "sun",
        f"{{ENV_REGEX_NS}}/Gear_{size}_Sun",
        pos=(sx, sy, staging_z + (spec.plate_thickness_m if include_ring else 0.045 - spec.gear_half_height_m)),
    )
    if include_ring:
        # In Stage 3 (ring insertion), sun is already seated on SunCenterJoint and never touches ring;
        # disabling its SDF collider avoids 128-res voxel overlap with the 4 pre-meshed planets.
        sun_cfg.spawn.collision_props[0].collision_enabled = False
    objects[f"gear_{size}_sun"] = sun_cfg
    if include_ring:
        objects[f"gear_{size}_ring"] = make_gear_part_cfg(
            size,
            "ring",
            f"{{ENV_REGEX_NS}}/Gear_{size}_Ring",
            pos=(sx, sy, staging_z + 0.045 - spec.gear_half_height_m),
        )
    return RigidObjectCollectionCfg(rigid_objects=objects)
