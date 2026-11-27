#!/usr/bin/env bash
# Run real teacher and both OpenVLA paths without an optimizer.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

: "${TEACHER_PYTHON:?Set TEACHER_PYTHON to the Python executable in your SAM3 environment}"
: "${ARCHIVE:?Set ARCHIVE to the existing RoboTwin beat_block_hammer ZIP}"
: "${SAM3_CHECKPOINT:?Set SAM3_CHECKPOINT to the SAM3 checkpoint}"
: "${BPE_PATH:?Set BPE_PATH to bpe_simple_vocab_16e6.txt.gz}"
OPENVLA_PYTHON="${OPENVLA_PYTHON:-$ROOT/.venv-openvla/bin/python}"
STATISTICS="${STATISTICS:-$ROOT/examples/openvla/configs/robotwin_hammer_statistics.json}"
BASE_MODEL="${BASE_MODEL:-$ROOT/outputs/openvla/foundation/openvla-7b}"
SAM3_ROOT="${SAM3_ROOT:-$ROOT/src/sam3}"
OUTPUT="${OUTPUT:-$ROOT/outputs/openvla/real-flow-$(date +%Y%m%d-%H%M%S)}"

for FILE in "$TEACHER_PYTHON" "$OPENVLA_PYTHON" "$ARCHIVE" "$STATISTICS" "$SAM3_CHECKPOINT" "$BPE_PATH"; do
  if [[ ! -f "$FILE" ]]; then
    printf 'Missing input: %s\n' "$FILE" >&2
    exit 1
  fi
done
if [[ ! -d "$BASE_MODEL" || ! -d "$SAM3_ROOT" ]]; then
  printf 'BASE_MODEL and SAM3_ROOT must point to existing directories.\n' >&2
  exit 1
fi

"$TEACHER_PYTHON" -u scripts/openvla/run_flow.py prepare \
  --archive "$ARCHIVE" --statistics "$STATISTICS" --output "$OUTPUT"
"$TEACHER_PYTHON" -u scripts/openvla/run_flow.py teacher \
  --output "$OUTPUT" --checkpoint "$SAM3_CHECKPOINT" \
  --bpe-path "$BPE_PATH" --sam3-root "$SAM3_ROOT" | tee "$OUTPUT/teacher.log"
for VARIANT in openvla oft; do
  "$OPENVLA_PYTHON" -u scripts/openvla/run_flow.py student \
    --output "$OUTPUT" --base-model "$BASE_MODEL" --variant "$VARIANT" \
    | tee "$OUTPUT/$VARIANT.log"
done
printf 'Flow report: %s/full-flow-report.json\n' "$OUTPUT"
