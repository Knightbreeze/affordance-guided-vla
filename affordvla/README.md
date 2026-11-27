# AffordVLA (π0.5 + affordance alignment)

π0.5 with a training-only affordance alignment loss, built on [openpi](https://github.com/Physical-Intelligence/openpi)
(PyTorch path). All π0.5 experiments in this repository use this package and differ only in the config.

## What was added to openpi

| File | Purpose |
|---|---|
| `src/openpi/models_pytorch/pi0_aff_pytorch.py` | π0.5 with the alignment loss on the visual tokens of layer `vla_layers_align` |
| `src/openpi/models_pytorch/projectors.py` | LayerNorm + two-layer MLP projector into the teacher space |
| `src/openpi/models_pytorch/aff_align_utils.py` | positional encoding P and bilinear resizing of the target to 16x16 |
| `src/openpi/models_pytorch/alignment_teachers.py` | frozen DINOv2 / SigLIP teachers (alignment-target ablation) |
| `src/openpi/models_pytorch/sam3_native_teacher.py` | native SAM3 teacher with a fixed noun |
| `src/openpi/models_pytorch/affordance_microbatch.py` | runs the frozen teacher in micro-batches |
| `src/sam3/` | SAM3 with the affordance fusion encoder (the teacher). Only the inference modules are included, not SAM3's training and benchmark code |
| `src/openpi/training/config.py` | one named config per experiment (end of file) |
| `scripts/train_pytorch.py` | training with teacher-feature caching |
| `scripts/probe_grad.py` | gradient analysis of the action and alignment losses |
| `scripts/run_robotwin_experiment.sh` | trains one config on the five RoboTwin tasks |

Main config fields: `alignment_teacher` (`sam3`, `sam3_raw`, `sam3_native`, `dinov2`, `siglip`),
`aff_prompt_override`, `vla_layers_align`, `align_loss_coeff` (λ), `use_aff_pe`, `teacher_cache_mode`.

## Setup

```bash
cd affordvla
uv sync                      # or: pip install -e . -e packages/openpi-client -e src/sam3
export AFFORDVLA_DATA_ROOT=../data AFFORDVLA_CKPT_ROOT=../ckpt
```

## Train

```bash
bash scripts/run_robotwin_experiment.sh affordvla_robotwin 42         # one model per task
# a single task, by hand:
python scripts/compute_norm_stats.py --config-name affordvla_robotwin
python scripts/train_pytorch.py affordvla_robotwin --exp_name affordvla-bread-basket-seed42 --seed 42
```
