# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Runtime ManagerBasedRLEnv subclass (kept separate from env_cfg so pxr loads only after SimulationApp)."""

from __future__ import annotations

from isaaclab.cloner import CloneCfg, InclusionSet
from isaaclab.envs import ManagerBasedRLEnv

from forgis.assets.gears import GEAR_SIZES, GearSize

from .env_cfg import BalanceEnvCfg


def _scale_physx_gpu_buffers(sim_cfg, num_envs: int) -> None:
    """Scale PhysX GPU patch/contact buffers to leverage 48 GB GPUs (e.g. 4096 envs on L40S)."""
    # Measured ~200 SDF rigid patches/env at 4096 envs (814k) -> allocate 512/env (~2.5x headroom)
    patch_cap = max(1 << 18, int(num_envs) * 512)
    contact_cap = max(1 << 22, int(num_envs) * 2048)
    pairs_cap = max(1 << 21, int(num_envs) * 2048)
    stack_bytes = 1 << 28 if num_envs >= 1024 else 1 << 26
    heap_bytes = 1 << 28 if num_envs >= 1024 else 1 << 26
    temp_bytes = 1 << 26 if num_envs >= 1024 else 1 << 24

    targets = (
        ("gpu_max_rigid_patch_count", patch_cap),
        ("gpu_max_rigid_contact_count", contact_cap),
        ("gpu_found_lost_pairs_capacity", pairs_cap),
        ("gpu_found_lost_aggregate_pairs_capacity", pairs_cap),
        ("gpu_total_aggregate_pairs_capacity", pairs_cap),
        ("gpu_collision_stack_size", stack_bytes),
        ("gpu_heap_capacity", heap_bytes),
        ("gpu_temp_buffer_capacity", temp_bytes),
    )
    for container_name in ("physx", "physics_cfg", "physics"):
        sub = getattr(sim_cfg, container_name, None)
        if sub is None:
            continue
        for attr, val in targets:
            if hasattr(sub, attr):
                setattr(sub, attr, max(int(getattr(sub, attr) or 0), val))


class SunGearEnv(ManagerBasedRLEnv):
    """Spawns strictly one compatible gear kit per environment (single-size or cycled across all 4 sizes)."""

    def __init__(self, cfg: BalanceEnvCfg, render_mode: str | None = None, **kwargs):
        _scale_physx_gpu_buffers(cfg.sim, int(cfg.scene.num_envs))
        if cfg.kit_size is not None:
            if cfg.kit_size not in GEAR_SIZES:
                raise ValueError(f"Unknown kit_size '{cfg.kit_size}'. Expected one of {GEAR_SIZES}.")
            active_sizes: tuple[GearSize, ...] = (cfg.kit_size,)
        else:
            active_sizes = GEAR_SIZES[: min(int(cfg.scene.num_envs), len(GEAR_SIZES))]

        for size in GEAR_SIZES:
            if size not in active_sizes:
                setattr(cfg.scene, f"kit_{size}", None)

        cfg.scene.replicate_physics = False
        if len(active_sizes) > 1:
            cfg.scene.clone_cfg = CloneCfg(
                replicate_physics=False,
                clone_combinations=[InclusionSet(assets=[f"kit_{size}"]) for size in active_sizes],
            )
        else:
            cfg.scene.clone_cfg = CloneCfg(replicate_physics=False)

        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
