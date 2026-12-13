#!/usr/bin/env bash
# Cluster A (2x A10G 24 GB): 2 parallel 1024-env sun-gear RL runs addressing mid-course hover,
# streaming live to WandB project "sun-gear-insertion" (detached via nohup setsid, no tmux needed).
#
# Usage (from /workspace/gear-assembly/forgis):
#   bash scripts/launch_2gpu_sun_sweep.sh           # Launch GPUs 0-1 in background
#   bash scripts/launch_2gpu_sun_sweep.sh --stop    # Stop both background runs cleanly
#   NUM_ENVS=1024 MAX_ITERS=2000 bash scripts/launch_2gpu_sun_sweep.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$REPO_DIR/logs/sun_sweep_2gpu_stdout"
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

# Cluster A (GPU 0..1) — Direct reward-hacking / mid-course hover fixes:
RUN_NAMES=(
  "sun_high_term_bonus"
  "sun_time_pressure"
)

RUN_OVERRIDES=(
  "env.rewards.seated_hold_bonus.weight=70.0 env.rewards.xy_pocket_align.weight=0.8 env.rewards.pre_mesh_hover.weight=0.2"
  "env.rewards.seated_hold_bonus.weight=60.0 env.rewards.time_penalty.weight=-0.5 env.rewards.axial_engagement.weight=4.0"
)

mkdir -p "$LOG_DIR"
: > "$PID_FILE"

for gpu in 0 1; do
  name="${RUN_NAMES[$gpu]}"
  overrides="${RUN_OVERRIDES[$gpu]}"
  logfile="$LOG_DIR/gpu${gpu}_${name}.log"
  stagger=$((gpu * 10))
  run_id="$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"

  # setsid + nohup keeps each GPU run alive after SSH disconnect in its own process group.
  # Unset container-default CUDA_VISIBLE_DEVICES=0 so all GPUs are visible and --device cuda:$gpu binds cleanly.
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
echo "Cluster A (2 GPUs) launched in background -> WandB project '$WANDB_PROJECT'."
echo "  Tail logs:  tail -f '$LOG_DIR'/gpu*.log"
echo "  Check GPUs: watch -n 2 nvidia-smi"
echo "  Stop all:   bash scripts/launch_2gpu_sun_sweep.sh --stop"
