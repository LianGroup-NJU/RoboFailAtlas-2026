# RoboFailAtlas

**Structured Reward Learning from Diverse Robot Failures**

<https://liangroup-nju.github.io/RoboFailAtlas-2026/>

This repository contains code for training and evaluating reward models, along
with adapters for policy learning.

## Quick start

Use Python 3.11 or later. Set up separate environments for the reward model and
the policy. See the [environment notes](requirements/README.md).

```bash
python -m pip install -e ".[config]"
python -m unittest discover -s tests -v
failatlas --help
```

Fill the paths in `.env.example`, then export the variables needed by your run.
Training requires external datasets, model checkpoints, and the qualified
RLinf/OpenPI/RoboTwin runtime.

```bash
bash scripts/train_rm.sh joint
bash scripts/train_rm.sh task-only
bash scripts/train_rm.sh t-only
bash scripts/evaluate_rm.sh
bash scripts/serve_rm.sh
bash scripts/train_ppo.sh beat_block_hammer
bash scripts/train_failure_sft.sh guided move_can_pot /path/to/new/run
```

## Layout

- `src/` contains the reward models, data interfaces, and evaluation code.
- `configs/` contains shared defaults, model variants, and task presets.
- `scripts/` provides entry points for training, evaluation, and model serving.
- `integrations/` contains PPO and failure-guided SFT adapters.
- `examples/` and `tests/` contain example data formats and CPU checks.

Presets inherit shared settings through `_base_`. Inspect a resolved config with
`failatlas config configs/rm_joint.json`.
