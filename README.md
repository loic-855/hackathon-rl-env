# hackthon-rl-env (`forgis`)

Isaac Lab 3.0 reinforcement learning environments for planetary gearbox assembly on a **UR12e + Robotiq 2F-140** robotic cell across four gear kit sizes (`130mm`, `140mm`, `150mm`, `160mm`).

## Registered Tasks

| Task ID | Description | Control & Policy |
| :--- | :--- | :--- |
| **`Forgis-Balance-Sun-Gear`** | Size-blind **sun-gear insertion** into a loose planetary carrier (inside-out grasp, D6 compliant mount, tooth friction & pose randomization). | 4-DoF Cartesian delta servo `(dx, dy, dz, dyaw)` with force limits (`Fz ≤ 18 N`, `Fxy ≤ 8 N`); asymmetric Actor-Critic PPO (`rsl_rl`). |
| **`Forgis-Balance-Ring-Gear`** | **Ring-gear insertion** onto pre-meshed planets + sun gear (concentric ring-center servoing, pinch grasp, force & drift protection). | 4-DoF concentric Cartesian delta servo `(dx, dy, dz, dyaw)`; asymmetric Actor-Critic PPO (`rsl_rl`). |
| **`Forgis-Sun-Residual`** *(+ `-Fast`, `-10Hz`)* | **Residual sun-gear insertion**: PPO policy learning residual corrections on top of the scripted insertion strategy with sim-to-real hardening. | Residual 4-DoF Cartesian delta servo on top of scripted base action; PPO (`rsl_rl`). |

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sync the environment (requires a local Isaac Lab checkout referenced in `[tool.uv.sources]` inside `pyproject.toml`):

```bash
uv sync
```

> **Note:** The Python package module name remains `forgis` (`src/forgis`) to keep imports and `isaaclab.tasks` entry points intact.

## Usage

### List environments
```bash
uv run isaaclab list_envs --show_presets
```

### Train with RSL-RL (PPO)
```bash
# Sun-gear insertion
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Forgis-Balance-Sun-Gear --headless

# Ring-gear insertion
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Forgis-Balance-Ring-Gear --headless

# Residual sun-gear insertion
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task Forgis-Sun-Residual --headless
```

Multi-GPU hyperparameter sweeps are available in `scripts/`:
- `scripts/launch_2gpu_sun_sweep.sh` / `scripts/launch_4gpu_sun_sweep.sh`
- `scripts/launch_6gpu_ring_sweep.sh`

### Play & Evaluate Checkpoints
```bash
# Play latest sun-gear checkpoint in a browser viewer (Viser on port 8080)
uv run --extra isaacsim --extra viser python scripts/play.py --viz viser

# Benchmark the N latest checkpoints back-to-back in one session
uv run --extra isaacsim python scripts/play_cycle_sun.py
uv run --extra isaacsim python scripts/play_cycle_ring.py
```

## Project Structure

```text
├── src/forgis/
│   ├── assets/
│   │   ├── gears.py              # 130/140/150/160mm planetary gear kit configs & USD assets
│   │   └── ur12e_cell.py         # UR12e + Robotiq 2F-140 cell geometry and articulation config
│   └── tasks/
│       ├── balance/
│       │   ├── config/sun_gear/  # Forgis-Balance-Sun-Gear env, config & PPO runner
│       │   ├── config/ring_gear/ # Forgis-Balance-Ring-Gear env, config & PPO runner
│       │   └── mdp/              # Shared actions, observations, rewards, events, D6 mount
│       └── residual/             # Forgis-Sun-Residual* residual PPO variants
└── scripts/                      # Training sweeps, play.py, and checkpoint cycle benchmarks
```
