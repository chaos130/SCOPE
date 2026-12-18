# SCOPE

Code for the paper **Learning More from Seeing Less: Self-Paced Observation Curricula for GUI Agents (AAAI 2027 Main Tech )**.

RL training code for GUI agents. Built on [EasyR1](EasyR1/) (a veRL fork), it runs GRPO on **Qwen2.5-VL** so the model can click, type, and otherwise act on screenshots and pages.

Default backbone: `Qwen2.5-VL-3B-Instruct`. Training uses **trajectory rollout**: each task is a sequence of fixed states, generated step by step, then scored with the matching benchmark reward.

## Benchmarks

| Name | Setting |
| --- | --- |
| Mind2Web | Multi-step web actions |
| AndroidControl | Android UI actions |
| OmniACT | Desktop GUI scripts |
| ScreenSpot-Pro | High-resolution click grounding |

Each dataset can be trained alone or mixed through the unified adapter.

## Layout

```
configs/      GRPO configs (per-benchmark and unified)
data/         Dataset adapters
rewards/      Task rewards
prompts/      Prompt templates
rollout/      Trajectory rollout
scripts/      Download, train, and eval entrypoints
experiments/  Experiment scripts (including challenger curriculum)
benchmarks/   Dataset download and verification
EasyR1/       RL training framework
docs/         Environment and data notes
```

## Quick start

See [docs/ENV_SETUP_CN.md](docs/ENV_SETUP_CN.md) for the environment, and [docs/BENCHMARK_DOWNLOAD.md](docs/BENCHMARK_DOWNLOAD.md) for models and data.

Train one benchmark:

```bash
BENCHMARK=mind2web LOGGER='["console"]' bash scripts/train_trajectory.sh
```

`BENCHMARK` can also be `android_control`, `omniact`, or `screenspot_pro`. Evaluate with `scripts/eval_trajectory.sh`.

## License

The repository root is Eclipse Public License 1.0. `EasyR1/` and third-party subtrees keep their original licenses.
