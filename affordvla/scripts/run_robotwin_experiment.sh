#!/usr/bin/env bash
# Train one experiment on the five RoboTwin 2.0 tasks (one model per task).
#
# Usage:  bash scripts/run_robotwin_experiment.sh <config_name> [seed] [num_gpus]
#   config_name  a config defined at the end of src/openpi/training/config.py, e.g. affordvla_robotwin
#   seed         42, 100 or 700 for the main comparison; 100 for all ablations (default: 42)
#   num_gpus     GPUs per run (default: 1)
#
# Environment:  AFFORDVLA_DATA_ROOT (default: data), AFFORDVLA_CKPT_ROOT (default: ckpt),
#               AFFORD_TEACHER_CACHE_DIR (optional, shares cached teacher features across runs),
#               TASKS (optional, space-separated subset of the five tasks),
#               TRAIN_ARGS (optional, extra arguments for train_pytorch.py, e.g. "--num_train_steps 100"),
#               PYTHON (optional, interpreter of the environment, default: python)
set -euo pipefail
CONFIG=${1:?usage: run_robotwin_experiment.sh <config_name> [seed] [num_gpus]}
SEED=${2:-42}
GPUS=${3:-1}
DATA_ROOT=${AFFORDVLA_DATA_ROOT:-data}
PYTHON=${PYTHON:-python}
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}   # the PyTorch trainer only uses JAX on the CPU for tree utilities
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -n "${TASKS:-}" ]]; then
  read -r -a TASKS <<< "$TASKS"
else
  TASKS=(beat_block_hammer place_bread_skillet place_bread_basket place_can_basket place_cans_plasticbox)
fi
read -r -a TRAIN_EXTRA <<< "${TRAIN_ARGS:-}"
naive_prompt() {  # object noun used by the SAM3 + naive prompt ablation
  case "$1" in
    beat_block_hammer) echo hammer ;;
    place_bread_skillet|place_bread_basket) echo bread ;;
    place_can_basket|place_cans_plasticbox) echo can ;;
  esac
}

for TASK in "${TASKS[@]}"; do
  REPO_ID="$DATA_ROOT/robotwin/${TASK}-aloha-agilex_clean_50"
  EXTRA=()
  if [[ "$CONFIG" == *sam3_naive ]]; then
    EXTRA+=(--aff_prompt_override "$(naive_prompt "$TASK")")
  fi
  "$PYTHON" scripts/compute_norm_stats.py --config-name "$CONFIG" --repo-id "$REPO_ID"
  "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$GPUS" scripts/train_pytorch.py "$CONFIG" \
    --exp_name "${CONFIG}-${TASK}-seed${SEED}" --seed "$SEED" --data.repo_id "$REPO_ID" ${EXTRA[@]+"${EXTRA[@]}"} ${TRAIN_EXTRA[@]+"${TRAIN_EXTRA[@]}"}
done
