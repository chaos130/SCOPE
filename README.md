# WebGUI_Code



## 1. Setup

Needs a conda env with `torch` + `vLLM` + `ray` + `transformers` (this repo was
built on torch 2.8 / vllm 0.11 / ray 2.55 / transformers 4.57).

```bash
pip install -r requirements-framework.txt
pip install -e EasyR1 --no-deps
pip install -q lxml pytest einops hf_transfer qwen-vl-utils
```

**flash-attn** must match your GPU arch. Prebuilt wheels fail on older glibc; if
`import flash_attn` fails, build from source:

```bash
bash scripts/_build_flash_attn.sh      # edit TORCH_CUDA_ARCH_LIST for your GPU
```

Paths default to repo-relative `models/` and `data/` (see `scripts/env_defaults.sh`).

## 2. Download model + benchmarks

```bash
# base model (~7.5GB)
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen/Qwen2.5-VL-3B-Instruct

# all four benchmarks into data/ (~9GB)
bash scripts/download_all_benchmarks.sh
bash scripts/verify_all_benchmarks.sh          # schema check
```

## 3. Run experiments

`BENCHMARK` ∈ `mind2web | android_control | omniact | screenspot_pro`; a fifth
`unified` mixes all four. Fixed experiment names → re-running resumes from the
last checkpoint. Results collect into `results/main_results.md`.

```bash
# ① + ②, all benchmarks
bash experiments/run_main_results.sh

# ③ our method (challenger curriculum)
bash experiments/run_ours.sh                         # all benchmarks
BENCHMARKS=unified bash experiments/run_ours.sh      # unified

# quick pass (small budget)
K_ROUNDS=2 SWEEP_N=32 SOLVER_STEPS=50 CHALLENGER_STEPS=30 bash experiments/run_ours.sh

# single condition
bash experiments/run_baseline_zeroshot.sh
MAX_STEPS=500 bash experiments/run_baseline_grpo.sh

# rebuild the results table from logs (no GPU)
bash experiments/collect_results.sh
```

### Dense-reward variants

`REWARD_DENSE` recomposes `overall` in the grounding rewards (screenspot / omniact
/ android) with a distance-graded `point_dense` term, so all-miss GRPO groups keep
a nonzero gradient. It never touches the verifiable `answer` key.

| variant | reward | curriculum | run |
|---|---|---|---|
| `ours`   | off   | yes | `bash experiments/run_ours.sh` |
| `ours_2` | point | yes | `VARIANT=ours_2 bash experiments/run_ours.sh` |
| `ours_3` | full  | yes | `VARIANT=ours_3 bash experiments/run_ours.sh` |
| `ours_4` | full  | no  | `bash experiments/run_ours4.sh` |

## 4. Metrics

Every eval run dumps per-step trajectories; `experiments/official_metrics.py`
reduces them to official tables in `results/official_<exp>.{md,tsv}` (run
automatically after each eval, or re-run offline):

```bash
python experiments/official_metrics.py --dump_dir logs/val_dumps/<exp>
```

| benchmark | official metrics |
|---|---|
| mind2web | element_acc · op_f1 · step_acc · task_sr |
| android_control | step_acc · episode_acc |
| omniact | sequence_score · action_score (length-weighted) |
| screenspot_pro | click_acc + text/icon + per-group/platform |

**Cost-success frontier** — success vs. mean prompt tokens across budget levels,
with compression ratio and AUC:

```bash
python experiments/frontier.py --bench mind2web --tag ours
# -> results/frontier_mind2web_ours.md
```

## 5. Knobs (env vars)

`BENCHMARKS` · `MAX_STEPS` (500) · `EVAL_N` (100; `0`/empty = full val) ·
`ROLLOUT_BATCH_SIZE` (8) · `ROLLOUT_N` (4) · `VAL_FREQ` · `SAVE_FREQ` ·
`MODEL_PATH` · `LOGGER` (add `wandb` + `WANDB_API_KEY` to log to W&B).

③ knobs: `VARIANT` · `K_ROUNDS` · `SAVINGS_WEIGHTS` · `SWEEP_N` · `PHAT_M` ·
`SUCCESS_THR` · `INFORMATIVE_DELTA` · `SOLVER_STEPS` · `CHALLENGER_STEPS` ·
`FRONTIER_EVAL` (defaults in `experiments/method_ours.env`).

Quick test: `MAX_STEPS=1 EVAL_N=8 BENCHMARK=mind2web bash scripts/train_trajectory.sh`.

## 6. Notes

- Tuned for GPUs with **≥70GB VRAM each** (auto no-offload FAST profile); falls
  back to a slower CPU-offload profile on 24GB cards.
- Trajectory rollout makes per-step row counts variable, so
  `worker.actor.global_batch_size` **must stay 1** (the engine enforces it);
  raise throughput via `ROLLOUT_BATCH_SIZE`.
- Checkpoints: `EasyR1/checkpoints/grpo_curriculum/`. Base model + data are not in
  this package — download them per §2.
```
WebGUI_Code/
  benchmarks/  downloaders        configs/     per-benchmark yaml
  data/adapters/ dataset adapters prompts/     state/prompt builders
  rewards/     reward functions   rollout/     trajectory rollout
  experiments/ run scripts        scripts/     train/eval engine + setup
  EasyR1/      verl backend
```
