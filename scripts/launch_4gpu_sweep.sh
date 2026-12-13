#!/usr/bin/env bash
# Launch 4 parallel 2048-env sun-gear RL training runs across a 4-GPU node (1 run per GPU in tmux).
#
# Usage (from /workspace/gear-assembly/forgis):
#   bash scripts/launch_4gpu_sweep.sh                 # TensorBoard logging (default)
#   bash scripts/launch_4gpu_sweep.sh --wandb         # Also stream all 4 GPUs to WandB
#   NUM_ENVS=2048 MAX_ITERS=1500 bash scripts/launch_4gpu_sweep.sh
#
# Attach to live logs:   tmux attach -t forgis_4gpu
# Switch windows:        Ctrl-b 0 / 1 / 2 / 3  (detach: Ctrl-b d)

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_NAME="${SESSION_NAME:-forgis_4gpu}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-1500}"
USE_WANDB=0

for arg in "$@"; do
  case "$arg" in
    --wandb) USE_WANDB=1 ;;
    *) echo "Unknown argument: $arg"; exit 1 ;;
  esac
done

UV_EXTRAS="--extra isaacsim"
LOGGER_ARGS=""
if [[ "$USE_WANDB" -eq 1 ]]; then
  UV_EXTRAS="--extra isaacsim --extra wandb"
  LOGGER_ARGS="--logger wandb --log_project_name forgis_sun_gear"
fi

# 4 experiments (GPU 0..3):
#   GPU 0: baseline reference (default config)
#   GPU 1: 2-3x stiffer D6 sun-gear articulation
#   GPU 2: 2-3x stiffer D6 + delayed/gentler XY curriculum (88% threshold, 512 eps/step, 0.5 mm step)
#   GPU 3: sim2real-hardened (50-150 ms servo delay, 0.25 rad/s cap, smoother actions, wider friction/grasp/Z DR)
RUN_NAMES=(
  "gpu0_baseline"
  "gpu1_stiff_d6"
  "gpu2_stiff_d6_slow_curr"
  "gpu3_sim2real_hardened"
)

RUN_OVERRIDES=(
  ""
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[2.0,3.0]"
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[2.0,3.0] env.curriculum.carrier_xy_radius.params.promote_threshold=0.88 env.curriculum.carrier_xy_radius.params.min_episodes_between_updates=512 env.curriculum.carrier_xy_radius.params.step_up_m=0.0005"
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[1.0,2.5] env.events.setup_d6_mount_and_friction.params.tooth_mu_range=[0.12,0.45] +env.events.setup_d6_mount_and_friction.params.ecc_xy_m=0.0012 +env.events.setup_d6_mount_and_friction.params.ecc_tilt_rad=0.026 env.events.setup_sun_gear_scene.params.table_z_noise_m=0.0025 env.actions.cartesian_servo.max_delay_steps=3 env.actions.cartesian_servo.max_joint_vel_rad_s=0.25 env.rewards.action_rate.weight=-0.04 env.rewards.carrier_drift_penalty.weight=-5.0"
)

mkdir -p "$REPO_DIR/logs/sweep_stdout"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "[ERROR] tmux session '$SESSION_NAME' already exists. Kill it first: tmux kill-session -t $SESSION_NAME"
  exit 1
fi

for gpu in 0 1 2 3; do
  name="${RUN_NAMES[$gpu]}"
  overrides="${RUN_OVERRIDES[$gpu]}"
  logfile="$REPO_DIR/logs/sweep_stdout/${name}.log"
  stagger=$((gpu * 10))

  cmd="cd '$REPO_DIR' && sleep $stagger && CUDA_VISIBLE_DEVICES=$gpu uv run $UV_EXTRAS isaaclab train \
    --rl_library rsl_rl \
    --task Forgis-Balance-Sun-Gear \
    --num_envs $NUM_ENVS \
    --max_iterations $MAX_ITERS \
    --device cuda:0 \
    $LOGGER_ARGS \
    agent.run_name=$name \
    $overrides \
    2>&1 | tee '$logfile'"

  if [[ "$gpu" -eq 0 ]]; then
    tmux new-session -d -s "$SESSION_NAME" -n "$name" "bash -lc \"$cmd\""
  else
    tmux new-window -t "$SESSION_NAME" -n "$name" "bash -lc \"$cmd\""
  fi
  echo "[LAUNCHED] GPU $gpu -> $name (stagger ${stagger}s, log: $logfile)"
done

echo ""
echo "All 4 GPU runs launched in tmux session '$SESSION_NAME'."
echo "  Attach:      tmux attach -t $SESSION_NAME"
echo "  Windows:     Ctrl-b 0..3  (detach: Ctrl-b d)"
echo "  TensorBoard: tensorboard --logdir '$REPO_DIR/logs/rsl_rl/forgis_sun_gear_ppo' --port 6006 --bind_all"
