# SmolVLA + affordance alignment

SmolVLA with LoRA on the VLM, trained with and without the affordance alignment loss on the visual tokens of
the main camera. Built on `lerobot==0.6.2`.

| Setting | Value |
|---|---|
| Base model | `lerobot/smolvla_robotwin` (revision `eb55d3a`), SmolVLM2-500M backbone, first 16 layers |
| Alignment | layer 10 of 16 (`alignment.layer_index` 9, 0-based), 8x8 main-camera tokens, tokenwise cosine |
| Target / projector | resize(Z_aff + P) with P scaled by 0.1; LayerNorm + two-layer MLP, as in AffordVLA |
| λ (`alignment.coefficient`) | 0.5 (0 for the baseline) |
| LoRA | VLM layers up to the aligned one (0-9), q/k/v/o, rank 16, alpha 32 |
| Steps / batch / lr | 20,000 / 64 / 1e-4 (official SmolVLA default), 1,000 warm-up steps, cosine to 2.5e-6 |
| Action chunk | 50 predicted, the first 8 executed at evaluation |
| Seed | 1000 |

The ten recipes (5 tasks x 2 variants) are in `configs/`. The pair for each task differs only in
`alignment.coefficient`.

## Run

```bash
cd smolvla_afford
pip install -e .
export SMOLVLA_CKPT_ROOT=../ckpt SMOLVLA_SOURCE_ROOT=../data/robotwin \
       SMOLVLA_DATA_ROOT=../data/smolvla_prepared SMOLVLA_CACHE_ROOT=../data/smolvla_teacher_cache \
       SMOLVLA_OUTPUT_ROOT=checkpoints
python scripts/make_configs.py                                    # write configs/ with these paths
python -m smolvla_afford.prepare_data --source-root $SMOLVLA_SOURCE_ROOT --output-root $SMOLVLA_DATA_ROOT
python -m smolvla_afford.cache_teacher --data-root $SMOLVLA_DATA_ROOT --cache-root $SMOLVLA_CACHE_ROOT \
  --teacher-project ../openvla_oft_afford --sam3-root ../affordvla/src/sam3 \
  --checkpoint ../ckpt/sam3/sam3.pt --bpe ../affordvla/src/sam3/assets/bpe_simple_vocab_16e6.txt.gz
python -m smolvla_afford.train --recipe configs/smolvla_afford/beat_block_hammer.json --receipt-root runs
python -m smolvla_afford.train --recipe configs/smolvla/beat_block_hammer.json --receipt-root runs
```

The teacher features are produced by the same SAM3 teacher code as OpenVLA-OFT (`--teacher-project`).
Tests: `pytest tests`.
