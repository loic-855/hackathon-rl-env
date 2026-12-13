#!/usr/bin/env bash
# Launch 6 parallel 2048-env ring-gear RL runs across a 6-GPU node (1 run per GPU in tmux)
# streaming live to WandB project "ring-gear-insertion".
#
# Usage (from /workspace/gear-assembly/forgis):
#   bash scripts/launch_6gpu_ring_sweep.sh
#   NUM_ENVS=2048 MAX_ITERS=2000 bash scripts/launch_6gpu_ring_sweep.sh
#
# Attach to live logs:   tmux attach -t forgis_ring_6gpu
# Switch windows:        Ctrl-b 0..5  (detach: Ctrl-b d)

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_NAME="${SESSION_NAME:-forgis_ring_6gpu}"
NUM_ENVS="${NUM_ENVS:-2048}"
MAX_ITERS="${MAX_ITERS:-2000}"
WANDB_PROJECT="${WANDB_PROJECT:-ring-gear-insertion}"

# 6 experiments (GPU 0..5):
#   GPU 0: baseline reference (default RingEnvCfg + RingPPORunnerCfg)
#   GPU 1: 2-3x stiffer cantilevered rim D6 mount
#   GPU 2: finer XY/yaw precision (0.7 mm / 0.8 deg) + stronger axial pull + calmer init_std=0.35
#   GPU 3: stiffer rim D6 + delayed/gentler XY curriculum (85% threshold, 512 eps/step, 0.4 mm step)
#   GPU 4: wider yaw sweep (2.5 deg) + freer planet peg drag + higher entropy (0.006)
#   GPU 5: sim2real-hardened (50-150 ms delay, 0.25 rad/s cap, smoother actions, wider friction/grasp/Z/corridor DR)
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
  "env.events.setup_d6_mount_and_friction.params.compliance_scale_range=[1.2,2.5] env.events.setup_d6_mount_and_friction.params.tooth_mu_range=[0.12,0.45] +env.events.setup_d6_mount_and_friction.params.ecc_xy_m=0.0012 +env.events.setup_d6_mount_and_friction.params.ecc_tilt_rad=0.026 env.events.setup_ring_gear_scene.params.table_z_noise_m=0.0025 env.events.setup_ring_gear_scene.params.corridor_jitter_rad=0.14 env.actions.cartesian_servo.max_delay_steps=3 env.actions.cartesian_servo.max_joint_vel_rad_s=0.25 env.rewards.action_rate.weight=-0.04"
)

mkdir -p "$REPO_DIR/logs/ring_sweep_stdout"

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "[ERROR] tmux session '$SESSION_NAME' already exists. Kill it first: tmux kill-session -t $SESSION_NAME"
  exit 1
fi

for gpu in 0 1 2 3 4 5; do
  name="${RUN_NAMES[$gpu]}"
  overrides="${RUN_OVERRIDES[$gpu]}"
  logfile="$REPO_DIR/logs/ring_sweep_stdout/${name}.log"
  stagger=$((gpu * 10))

  cmd="cd '$REPO_DIR' && sleep $stagger && CUDA_VISIBLE_DEVICES=$gpu uv run --extra isaacsim --extra wandb isaaclab train \
    --rl_library rsl_rl \
    --task Forgis-Balance-Ring-Gear \
    --num_envs $NUM_ENVS \
    --max_iterations $MAX_ITERS \
    --device cuda:0 \
    --logger wandb \
    --log_project_name '$WANDB_PROJECT' \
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
echo "All 6 GPU runs launched in tmux session '$SESSION_NAME' -> WandB project '$WANDB_PROJECT'."
echo "  Attach:  tmux attach -t $SESSION_NAME"
echo "  Windows: Ctrl-b 0..5  (detach: Ctrl-b d)"
