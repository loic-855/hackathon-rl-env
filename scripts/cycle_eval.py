# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Cycle through the N latest trained RSL-RL variants for K assemblies each in a single Isaac Lab session.

Hot-swaps checkpoints in-place (zero sim/Viser restart) and prints a per-model scoreboard.
"""

from __future__ import annotations

import argparse
import contextlib
import pathlib
import re
import time


def _ckpt_step(path: pathlib.Path) -> int:
    m = re.search(r"model_(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else -1


def discover_latest_variants(
    log_root: pathlib.Path,
    num_models: int = 5,
    pattern: str = "",
) -> list[tuple[str, pathlib.Path]]:
    """Return up to ``num_models`` newest run dirs as ``[(run_name, latest_model_pt), ...]``."""
    if not log_root.is_dir():
        raise FileNotFoundError(f"Log directory not found: {log_root}")

    candidates: list[tuple[float, str, pathlib.Path]] = []
    for run_dir in log_root.iterdir():
        if not run_dir.is_dir():
            continue
        if pattern and pattern not in run_dir.name:
            continue
        ckpts = [p for p in run_dir.glob("model_*.pt") if p.is_file()]
        if not ckpts:
            continue
        newest_ckpt = max(ckpts, key=lambda p: (_ckpt_step(p), p.stat().st_mtime))
        candidates.append((newest_ckpt.stat().st_mtime, run_dir.name, newest_ckpt))

    if not candidates:
        raise FileNotFoundError(f"No checkpoints matching pattern={pattern!r} under {log_root}")

    # Pick the N most recently updated runs, ordered oldest->newest (or newest-first) for clean cycling
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = [(name, ckpt) for _, name, ckpt in candidates[:num_models]]
    selected.sort(key=lambda item: item[0])
    return selected


def run_cycle(argv: list[str], *, default_task: str, default_num_envs: int = 1) -> None:
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_rl.entrypoints.common import (
        add_common_play_args,
        apply_env_overrides,
        close_env,
        create_isaaclab_env,
        normalize_task_name,
        set_hydra_args,
    )
    import importlib.metadata

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    import forgis.tasks.balance.config.ring_gear  # noqa: F401
    import forgis.tasks.balance.config.sun_gear  # noqa: F401

    parser = argparse.ArgumentParser(description="Cycle through the latest trained RSL-RL variants.")
    add_common_play_args(
        parser,
        agent_default="rsl_rl_cfg_entry_point",
        agent_help="Name of the RL agent configuration entry point.",
    )
    parser.add_argument("--num_models", type=int, default=5, help="Number of latest run variants to cycle through.")
    parser.add_argument("--episodes", type=int, default=5, help="Assemblies (episodes) to run per RL model.")
    parser.add_argument("--pattern", type=str, default="", help="Optional substring filter on run directory names.")
    parser.add_argument("--loop", action="store_true", help="Loop through the models continuously until stopped.")
    add_launcher_args(parser)
    setup_preset_cli(parser)

    args_cli, hydra_args = parser.parse_known_args(argv)
    if not args_cli.task:
        args_cli.task = default_task
    if args_cli.num_envs is None:
        args_cli.num_envs = default_num_envs

    args_cli.task = normalize_task_name(args_cli.task)
    set_hydra_args(hydra_args)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    apply_env_overrides(env_cfg, args_cli)

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    log_root = repo_root / "logs" / "rsl_rl" / agent_cfg.experiment_name
    variants = discover_latest_variants(log_root, num_models=args_cli.num_models, pattern=args_cli.pattern)

    print(f"\n[cycle_eval] Task: {args_cli.task} | {len(variants)} models x {args_cli.episodes} assemblies")
    for idx, (run_name, ckpt) in enumerate(variants, 1):
        print(f"  {idx}. {run_name}  ({ckpt.name})")
    print("")

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        import torch

        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        u_env = env.unwrapped
        state = getattr(u_env, "ring_gear_state", None) or getattr(u_env, "sun_gear_state", None)
        dt = float(u_env.step_dt)

        while True:
            scoreboard: list[tuple[str, str, int, int, float, float]] = []
            for m_idx, (run_name, ckpt) in enumerate(variants, 1):
                print("=" * 80)
                print(f"[MODEL {m_idx}/{len(variants)}] {run_name}  ->  {ckpt.name}")
                print("=" * 80)
                runner.load(str(ckpt))
                policy = runner.get_inference_policy(device=u_env.device)

                env.reset()
                obs = env.get_observations()
                completed = 0
                successes = 0
                depths: list[float] = []
                forces: list[float] = []
                ep_steps = torch.zeros(u_env.num_envs, device=u_env.device, dtype=torch.long)
                ep_max_depth = torch.zeros(u_env.num_envs, device=u_env.device)
                ep_peak_f = torch.zeros(u_env.num_envs, device=u_env.device)

                while completed < args_cli.episodes:
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        actions = policy(obs)
                    obs, _, dones, _ = env.step(actions)
                    policy.reset(dones)
                    ep_steps += 1
                    done_mask = dones.bool()
                    if state is not None:
                        alive = ~done_mask
                        ep_max_depth[alive] = torch.maximum(ep_max_depth[alive], state.depth_frac[alive])
                        ep_peak_f[alive] = torch.maximum(ep_peak_f[alive], state.peak_force_n[alive])

                    done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1)
                    if done_ids.numel() > 0:
                        tm = u_env.termination_manager
                        succ_flags = tm.get_term("seated_success")
                        abort_flags = tm.get_term("force_abort")
                        to_flags = tm.get_term("time_out")
                        for eid_t in done_ids:
                            if completed >= args_cli.episodes:
                                break
                            eid = int(eid_t.item())
                            completed += 1
                            is_succ = bool(succ_flags[eid].item())
                            if is_succ:
                                successes += 1
                                outcome = "SUCCESS"
                            elif bool(abort_flags[eid].item()):
                                outcome = "FORCE_ABORT"
                            elif bool(to_flags[eid].item()):
                                outcome = "TIMEOUT"
                            else:
                                outcome = "SLIP/FAIL"

                            depth = 1.0 if is_succ else float(ep_max_depth[eid].item())
                            pk_f = float(ep_peak_f[eid].item())
                            dur_s = float(ep_steps[eid].item()) * dt
                            depths.append(depth)
                            forces.append(pk_f)
                            print(
                                f"  assembly {completed}/{args_cli.episodes} (env {eid}): "
                                f"{outcome:<11s} | t={dur_s:4.2f}s | max_depth={depth*100:5.1f}% | peakF={pk_f:5.1f}N"
                            )
                        ep_steps[done_ids] = 0
                        ep_max_depth[done_ids] = 0.0
                        ep_peak_f[done_ids] = 0.0

                    if getattr(args_cli, "real_time", False):
                        sleep_s = dt - (time.perf_counter() - t0)
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)

                mean_d = sum(depths) / max(len(depths), 1)
                mean_f = sum(forces) / max(len(forces), 1)
                scoreboard.append((run_name, ckpt.name, successes, completed, mean_d, mean_f))

            print("\n" + "=" * 80)
            print(f"SCOREBOARD — {args_cli.task} ({args_cli.episodes} assemblies / model)")
            print("-" * 80)
            print(f"{'Model':<42s} | {'Ckpt':<12s} | {'Succ':<6s} | {'Depth':<6s} | {'PeakF':<6s}")
            print("-" * 80)
            for run_name, ckpt_name, succ, tot, mean_d, mean_f in scoreboard:
                print(
                    f"{run_name[-42:]:<42s} | {ckpt_name:<12s} | {succ}/{tot:<4d} | {mean_d*100:5.1f}% | {mean_f:5.1f}N"
                )
            print("=" * 80 + "\n")

            if not args_cli.loop:
                break
