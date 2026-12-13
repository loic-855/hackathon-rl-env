#!/usr/bin/env bash
# Launch 6 parallel 1024-env ring-gear RL runs across a 6-GPU node (detached via nohup, no tmux needed)
# streaming live to WandB project "ring-gear-insertion".
#
# Usage (from /workspace/gear-assembly/forgis):
#   bash scripts/launch_6gpu_ring_sweep.sh           # Launch all 6 GPUs in background
#   bash scripts/launch_6gpu_ring_sweep.sh --stop    # Stop all 6 background runs cleanly
#   NUM_ENVS=1024 MAX_ITERS=2000 bash scripts/launch_6gpu_ring_sweep.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_DIR/logs/ring_sweep_stdout"
PID_FILE="$LOG_DIR/pids.txt"
NUM_ENVS="${NUM_ENVS:-1024}"
MAX_ITERS="${MAX_ITERS:-2000}"
WANDB_PROJECT="${WANDB_PROJECT:-ring-gear-insertion}"

if [[ "${1:-}" == "--stop" ]]; then
  if [[ -f "$PID_FILE" ]]; then
    while read -r pid name; do
      [[ -n "$pid" ]] && kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
      echo "[STOPPED] $name (pgid/pid $pid)"
    done < "$PID_FILE"
    rm -f "$PID_FILE"
  else
    echo "No active PID file at $PID_FILE"
  fi
  exit 0
fi

# 6 experiments (GPU 0..5):
RUN_NAMES=(
  "gpu0_baseline"
  "gpu1_stiff_rim"
  "gpu2_fine_precision"
  "gpu3_stiff_slow_curr"
  "gpu4_wide_search"
  "gpu5_sim2real_hardened"
)

RUN_OVERRIDES=(
  ""
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[2.0,3.0]"
  "env.actions.cartesian_servo.xy_scale_m=0.0007 env.actions.cartesian_servo.yaw_scale_rad=0.014 env.rewards.axial_engagement.weight=10.0 agent.actor.distribution_cfg.init_std=0.35"
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[2.0,3.0] env.curriculum.carrier_xy_radius.params.promote_threshold=0.85 env.curriculum.carrier_xy_radius.params.min_episodes_between_updates=512 env.curriculum.carrier_xy_radius.params.step_up_m=0.0004"
  "env.actions.cartesian_servo.yaw_scale_rad=0.044 env.events.setup_d6_mount_and_friction.params.planet_peg_damping_range=[0.005,0.025] agent.algorithm.entropy_coef=0.006"
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[1.2,2.5] env.events.setup_d6_mount_and_friction.params.tooth_mu_range=[0.12,0.45] env.events.setup_d6_mount_and_friction.params.ecc_xy_m=0.0012 env.events.setup_d6_mount_and_friction.params.ecc_tilt_rad=0.026 env.events.setup_ring_gear_scene.params.table_z_noise_m=0.0025 env.events.setup_ring_gear_scene.params.corridor_jitter_rad=0.14 env.actions.cartesian_servo.max_delay_steps=3 env.actions.cartesian_servo.max_joint_vel_rad_s=0.25 env.rewards.action_rate.weight=-0.04"
)

mkdir -p "$LOG_DIR"
: > "$PID_FILE"

for gpu in 0 1 2 3 4 5; do
  name="${RUN_NAMES[$gpu]}"
  overrides="${RUN_OVERRIDES[$gpu]}"
  logfile="$LOG_DIR/${name}.log"
  stagger=$((gpu * 10))

  run_id="$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"

  # setsid + nohup keeps each GPU run alive after SSH disconnect in its own process group.
  # Unset container-default CUDA_VISIBLE_DEVICES=0 so all GPUs are visible and --device cuda:$gpu binds cleanly.
  nohup setsid bash -lc "cd '$REPO_DIR' && unset CUDA_VISIBLE_DEVICES && sleep $stagger && WANDB_RUN_ID=$run_id uv run --extra isaacsim --extra wandb isaaclab train \
    --rl_library rsl_rl \
    --task Forgis-Balance-Ring-Gear \
    --num_envs $NUM_ENVS \
    --max_iterations $MAX_ITERS \
    --device cuda:$gpu \
    --logger wandb \
    --log_project_name '$WANDB_PROJECT' \
    agent.run_name=$name \
    $overrides" > "$logfile" 2>&1 < /dev/null &

  pid=$!
  echo "$pid $name" >> "$PID_FILE"
  echo "[LAUNCHED] GPU $gpu -> $name (pid $pid, stagger ${stagger}s, log: $logfile)"
done

echo ""
echo "All 6 GPU runs launched in background -> WandB project '$WANDB_PROJECT'."
echo "  Tail logs:  tail -f '$LOG_DIR'/gpu*.log"
echo "  Check GPUs: watch -n 2 nvidia-smi"
echo "  Stop all:   bash scripts/launch_6gpu_ring_sweep.sh --stop"
