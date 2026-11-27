# Affordance-Guided Vision-Language-Action Models

The visual representations of most vision-language-action (VLA) models are dominated by the global appearance
of objects rather than by the functional regions a task depends on, such as the handle to grasp or the opening
to place into. Explicit affordance methods address this by injecting masks or adding external perception
modules, which needs extra annotations and adds perception errors and inference latency.

This repository implements **implicit affordance alignment** (AffordVLA). A frozen zero-shot affordance teacher,
SAM3 with an affordance fusion encoder, maps the RGB observation and a stage-wise affordance prompt to
task-conditioned affordance features. During training, the intermediate visual tokens of the VLA are projected
into the teacher space and aligned to these features with a cosine loss, added to the action loss with weight λ.
The teacher is removed at inference, so the deployed policy is unchanged and has no extra latency.

The code covers:

- **π0.5 + affordance alignment** (`affordvla/`, built on openpi): the method and the unaligned π0.5 baseline on
  five RoboTwin 2.0 tasks, with the teacher features computed once and cached before training.
- **Other VLA backbones**: the same alignment for OpenVLA-OFT (`openvla_oft_afford/`) and SmolVLA
  (`smolvla_afford/`), each with a matched baseline trained with λ = 0.
- **Alignment-target ablation**: the affordance teacher against generic dense targets (DINOv2, SigLIP, SAM3
  image-encoder features) and SAM3 prompted with only the object name.
- **Design ablations**: the aligned layer, the loss weight λ and the positional encoding of the target, plus a
  gradient analysis of the action and alignment losses.

The evaluation code (RoboTwin 2.0 rollouts and the AGD20K linear probe) is not part of this release.

## Repository layout

```
affordvla/            pi0.5 + affordance alignment (built on openpi); all pi0.5 experiments and ablations
openvla_oft_afford/   OpenVLA-OFT with and without affordance alignment
smolvla_afford/       SmolVLA with and without affordance alignment (built on LeRobot 0.6.2)
```

## Main settings

| | π0.5 / AffordVLA | OpenVLA-OFT | SmolVLA |
|---|---|---|---|
| Initialization | official `pi05_base` | official OpenVLA-7B | official `smolvla_robotwin` |
| Aligned layer | 12 of 18 | 16 of 32 | 10 of 16 |
| Alignment weight λ | 0.5 | 0.5 | 0.5 |
| Training steps | 30,000 | 30,000 | 20,000 |
| Batch size | 32 | 64 | 64 |
| Learning rate | 1e-4 (10k warm-up, cosine to 5e-5) | 5e-4 (official default) | 1e-4 (official default) |
| Seeds | 42, 100, 700 (ablations: 100) | 0 | 1000 |

All models are trained on 50 clean (Easy) demonstrations per task and evaluated with 100 trials per task
in the Easy and Hard settings of RoboTwin 2.0.

## Quick start

1. **Data.** Convert RoboTwin 2.0 demonstrations to LeRobot v2.1. Each dataset needs the stage-wise affordance
   prompts in `meta/aff_prompts.jsonl`, which the SAM3 teacher uses to compute the alignment target.
2. **Checkpoints.** Download the π0.5 base checkpoint (converted to PyTorch), SAM3, and, for the
   ablations, DINOv2 (`facebook/dinov2-base`) and SigLIP (`google/siglip-base-patch16-224`) into `ckpt/`.
3. **Train.**
   ```bash
   cd affordvla
   bash scripts/run_robotwin_experiment.sh affordvla_robotwin 42      # AffordVLA, seed 42
   bash scripts/run_robotwin_experiment.sh pi05_robotwin 42           # unaligned pi0.5
   ```
4. **Serve** a trained π0.5 / AffordVLA model with `affordvla/scripts/serve_policy.py`, or an OpenVLA-OFT model
   with `python -m openvla serve` (openpi-client websocket protocol, as used by RoboTwin 2.0).

Datasets, checkpoints and logs are not part of this repository.

## Switching the teacher or the backbone

**Teacher (π0.5).** The alignment target is chosen by the config fields `alignment_teacher` and `aff_dim`
(feature size of the target). Either pick the named config or override the fields of `affordvla_robotwin`
on the command line (`train_pytorch.py` arguments, or `TRAIN_ARGS` for `run_robotwin_experiment.sh`).

| Target | Named config | Equivalent override of `affordvla_robotwin` |
|---|---|---|
| Affordance teacher (ours): SAM3 fusion output with the stage-wise prompt | `affordvla_robotwin` | none |
| SAM3 + naive prompt (object name) | `affordvla_robotwin_teacher_sam3_naive` | `--aff_prompt_override hammer` |
| SAM3 Raw (image encoder, no prompt) | `affordvla_robotwin_teacher_sam3_raw` | `--alignment_teacher sam3_raw` |
| Native SAM3 memory with a fixed noun | none | `--alignment_teacher sam3_native --sam3_native_prompt hammer --teacher_cache_mode none` |
| DINOv2 ViT-B/14 | `affordvla_robotwin_teacher_dinov2` | `--alignment_teacher dinov2 --aff_dim 768 --teacher_cache_mode none` |
| SigLIP ViT-B/16 | `affordvla_robotwin_teacher_siglip` | `--alignment_teacher siglip --aff_dim 768 --teacher_cache_mode none` |
| No alignment (π0.5 baseline) | `pi05_robotwin` | `--align_loss_coeff 0 --teacher_cache_mode none` |

```bash
cd affordvla
bash scripts/run_robotwin_experiment.sh affordvla_robotwin_teacher_siglip 100            # named config
TRAIN_ARGS="--alignment_teacher siglip --aff_dim 768 --teacher_cache_mode none" \
  bash scripts/run_robotwin_experiment.sh affordvla_robotwin 100                       # same run via overrides
```

For the SAM3-based targets the frozen teacher is run once over the whole dataset before the first training step
and its features are cached (`teacher_cache_mode="full"`, shared across runs via `AFFORD_TEACHER_CACHE_DIR`).
DINOv2, SigLIP and the native SAM3 teacher run online. Other alignment settings are overridden the same way: `--vla_layers_align`
(aligned layer), `--align_loss_coeff` (λ) and `--use_aff_pe False` (no positional encoding).
OpenVLA-OFT and SmolVLA use the affordance teacher only, computed once offline by their `cache-teacher` step.

**Backbone.** Each VLA backbone is its own package with the same alignment recipe (target Z_aff + P,
LayerNorm + MLP projector, cosine loss, λ = 0.5). λ = 0 trains the matched baseline.

| Backbone | Package and entry point | Aligned vs. baseline | Aligned layer |
|---|---|---|---|
| π0.5 | `affordvla/`, `scripts/run_robotwin_experiment.sh <config>` | `affordvla_robotwin` vs. `pi05_robotwin` | `--vla_layers_align` (default 12 of 18) |
| OpenVLA-OFT | `openvla_oft_afford/`, `python -m openvla train --variant oft` | default vs. `--align-coeff 0` | `--align-layer` (default 16 of 32) |
| OpenVLA (autoregressive action tokens) | `openvla_oft_afford/`, `python -m openvla train --variant openvla` | default vs. `--align-coeff 0` | `--align-layer` |
| SmolVLA | `smolvla_afford/`, `python -m smolvla_afford.train --recipe <json>` | `configs/smolvla_afford/` vs. `configs/smolvla/` | `alignment.layer_index` in `scripts/make_configs.py` (default 9, i.e. 10 of 16) |

The step-by-step commands of each backbone are in its README.

## Third-party code

`affordvla/` is a modified copy of [openpi](https://github.com/Physical-Intelligence/openpi) (Apache-2.0)
and includes SAM3 (`affordvla/src/sam3`, under its own license). `smolvla_afford/` depends on
[LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0). Gemma weights are subject to the Gemma
terms in `affordvla/LICENSE_GEMMA.txt`.
