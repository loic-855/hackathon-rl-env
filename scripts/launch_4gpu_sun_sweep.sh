#!/usr/bin/env bash
# Cluster 3454e2 (4x A10G 24 GB): 4 parallel 1024-env sun-gear RL runs (v2 physics + one-shot terminal bonus),
# streaming live to WandB project "sun-gear-insertion" (detached via nohup setsid, no tmux needed).
#
# Usage (from /workspace/gear-assembly/forgis):
#   bash scripts/launch_4gpu_sun_sweep.sh           # Launch GPUs 0-3 in background
#   bash scripts/launch_4gpu_sun_sweep.sh --stop    # Stop all 4 background runs cleanly

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_DIR/logs/sun_sweep_4gpu_stdout"
PID_FILE="$LOG_DIR/pids.txt"
NUM_ENVS="${NUM_ENVS:-1024}"
MAX_ITERS="${MAX_ITERS:-2000}"
WANDB_PROJECT="${WANDB_PROJECT:-sun-gear-insertion}"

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

RUN_NAMES=(
  "sun_v2_baseline"
  "sun_v2_stiff_mount"
  "sun_v2_fine_descent"
  "sun_v2_sim2real_hardened"
)

RUN_OVERRIDES=(
  ""
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[1.8,2.8] env.rewards.lateral_force_l2.params.soft_limit_n=5.0"
  "env.actions.cartesian_servo.xy_scale_m=0.0010 env.actions.cartesian_servo.z_down_scale_m=0.0025 env.actions.cartesian_servo.yaw_scale_rad=0.04 env.curriculum.carrier_xy_radius.params.promote_threshold=0.85 env.curriculum.carrier_xy_radius.params.min_episodes_between_updates=512"
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[1.2,2.4] env.events.setup_d6_mount_and_friction.params.tooth_mu_range=[0.12,0.45] env.events.setup_d6_mount_and_friction.params.ecc_xy_m=0.0012 env.events.setup_d6_mount_and_friction.params.ecc_tilt_rad=0.026 env.actions.cartesian_servo.max_delay_steps=3 env.actions.cartesian_servo.max_joint_vel_rad_s=0.25 env.rewards.action_rate.weight=-0.03"
)

mkdir -p "$LOG_DIR"
: > "$PID_FILE"

for gpu in 0 1 2 3; do
  name="${RUN_NAMES[$gpu]}"
  overrides="${RUN_OVERRIDES[$gpu]}"
  logfile="$LOG_DIR/gpu${gpu}_${name}.log"
  stagger=$((gpu * 10))
  run_id="$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"

  nohup setsid bash -lc "cd '$REPO_DIR' && unset CUDA_VISIBLE_DEVICES && sleep $stagger && WANDB_RUN_ID=$run_id uv run --extra isaacsim --extra wandb isaaclab train \
    --rl_library rsl_rl \
    --task Forgis-Balance-Sun-Gear \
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
echo "Cluster 3454e2 (4 GPUs) launched in background -> WandB project '$WANDB_PROJECT'."
echo "  Tail logs:  tail -f '$LOG_DIR'/gpu*.log"
echo "  Check GPUs: watch -n 2 nvidia-smi"
echo "  Stop all:   bash scripts/launch_4gpu_sun_sweep.sh --stop"
