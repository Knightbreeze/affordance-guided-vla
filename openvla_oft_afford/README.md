# OpenVLA-OFT + affordance alignment

OpenVLA-OFT (parallel decoding of continuous action chunks with an L1 loss) on RoboTwin 2.0, with and
without the affordance alignment loss. The matched baseline is the same code with `--align-coeff 0`.

| Setting | Value |
|---|---|
| Base model | `openvla/openvla-7b` (revision `47a0ec7`) |
| Aligned layer | 16 of 32 (visual tokens of the main camera) |
| Target / projector | resize(Z_aff + P) with P scaled by 0.1; LayerNorm + two-layer MLP, as in AffordVLA |
| λ (`--align-coeff`) | 0.5 (0 for the baseline) |
| Steps / batch / lr | 30,000 / 64 / 5e-4 (official OFT default) with 1,000 warm-up steps |
| LoRA | rank 32, all linear layers, alpha 16 |
| Action chunk | 30 x 14 |
| Cameras | `cam_high`, `cam_left_wrist`, `cam_right_wrist` |
| Seed | 0 |

These values are the defaults of `python -m openvla train`.

## Run

```bash
cd openvla_oft_afford
export PYTHONPATH=$PWD/src:$PWD/../affordvla/packages/openpi-client/src
TASK=beat_block_hammer; DATA=outputs/openvla/$TASK

# 1. Convert one RoboTwin task (all 50 demonstrations used for training)
python -m openvla prepare-robotwin --source <robotwin_raw>/$TASK-aloha-agilex_clean_50 --output $DATA \
  --dataset-key $TASK --stage-prompts <dataset>/meta/aff_prompts.jsonl --val-fraction 0 \
  --camera-keys cam_high cam_left_wrist cam_right_wrist

# 2. Cache the SAM3 teacher features (run in the SAM3 environment)
python -m openvla cache-teacher --manifests $DATA/train.jsonl --cache-dir $DATA/teacher \
  --checkpoint ../ckpt/sam3/sam3.pt --bpe-path ../affordvla/src/sam3/assets/bpe_simple_vocab_16e6.txt.gz \
  --sam3-root ../affordvla/src/sam3

# 3. Train the aligned model and the matched baseline
COMMON="--variant oft --train-manifest $DATA/train.jsonl --statistics $DATA/dataset_statistics.json \
  --dataset-key $TASK --base-model ../ckpt/openvla-7b --drop-last"
python -m openvla train $COMMON --teacher-cache $DATA/teacher --output checkpoints/oft-afford/$TASK
python -m openvla train $COMMON --align-coeff 0 --output checkpoints/oft/$TASK

# 4. Serve a checkpoint for RoboTwin (openpi-client websocket protocol)
python -m openvla serve --checkpoint checkpoints/oft-afford/$TASK/<step>
```

`examples/openvla/deploy_policy.py` is the RoboTwin policy adapter, and `examples/openvla/tests/` holds the
unit tests (`pytest examples/openvla/tests`).
