# WebGUI_Code

一个基于多模态大语言模型（Qwen2.5-VL）的 Web/GUI 自动化强化学习训练框架。该项目实现了 Challenger Curriculum 训练方法，通过课程学习提升模型在网页和移动端 GUI 任务上的表现。

## 项目简介

WebGUI_Code 使用 Group Relative Policy Optimization (GRPO) 算法训练 Qwen2.5-VL-3B-Instruct 模型，支持四个主流 GUI 自动化基准测试：

| 基准测试 | 任务类型 | 官方指标 |
|---------|---------|---------|
| **Mind2Web** | 网页任务规划 | element_acc · op_f1 · step_acc · task_sr |
| **AndroidControl** | Android 应用控制 | step_acc · episode_acc |
| **OmniACT** | 桌面/网页自动化 | sequence_score · action_score |
| **ScreenSpot-Pro** | GUI 元素定位 | click_acc + 按组/平台细分 |

### 核心特性

- 🚀 **Challenger Curriculum**: 课程学习方法，根据任务难度动态调整训练预算
- 🔄 **多基准联合训练**: 支持统一数据集混合训练
- 📊 **密集奖励变体**: 支持 point_dense 和 full 两种密集奖励模式
- 💾 **检查点管理**: 自动保存与恢复训练状态

## 1. 环境配置

### 依赖要求

```bash
# 核心框架 (torch 2.8 / vllm 0.11 / ray 2.55 / transformers 4.57)
pip install -r requirements-framework.txt
pip install -e EasyR1 --no-deps
pip install -q lxml pytest einops hf_transfer qwen-vl-utils
```

### Flash Attention 安装

```bash
# 预编译 wheel（推荐）
# 访问 https://github.com/Dao-AILab/flash-attention/releases 选择匹配你 GPU 架构的版本

# 或从源码编译（当没有对应 wheel 时）
bash scripts/_build_flash_attn.sh
```

> ⚠️ **注意**: 需确保 GPU 计算能力 ≥ 7.0，显存 ≥ 24GB（推荐 70GB+）

### 目录默认路径

默认使用仓库相对路径 `models/` 和 `data/`，可通过 `scripts/env_defaults.sh` 自定义。

## 2. 下载模型与数据集

### 下载基座模型 (~7.5GB)

```bash
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen/Qwen2.5-VL-3B-Instruct
```

### 下载所有基准测试 (~9GB)

```bash
# 一键下载
bash scripts/download_all_benchmarks.sh

# 验证数据完整性
bash scripts/verify_all_benchmarks.sh
```

| 数据集 | 说明 |
|-------|------|
| Mind2Web | 网页任务数据集 |
| AndroidControl | Android UI 控制数据集 |
| OmniACT | 跨平台 GUI 动作数据集 |
| ScreenSpot-Pro | GUI 元素定位基准 |

## 3. 运行实验

### 快速开始

```bash
# ① + ② 基线方法（全部基准测试）
bash experiments/run_main_results.sh

# ③ 我们的方法（Challenger Curriculum）
bash experiments/run_ours.sh                         # 全部基准测试
BENCHMARKS=unified bash experiments/run_ours.sh      # 统一混合

# 小规模快速测试
K_ROUNDS=2 SWEEP_N=32 SOLVER_STEPS=50 CHALLENGER_STEPS=30 bash experiments/run_ours.sh
```

### 单独条件实验

```bash
# Zero-shot 基线
bash experiments/run_baseline_zeroshot.sh

# GRPO 训练基线
MAX_STEPS=500 bash experiments/run_baseline_grpo.sh
```

### 密集奖励变体

| 变体 | 奖励类型 | 课程学习 | 运行命令 |
|-----|---------|---------|---------|
| `ours` | 关闭 | 启用 | `bash experiments/run_ours.sh` |
| `ours_2` | point | 启用 | `VARIANT=ours_2 bash experiments/run_ours.sh` |
| `ours_3` | full | 启用 | `VARIANT=ours_3 bash experiments/run_ours.sh` |
| `ours_4` | full | 禁用 | `bash experiments/run_ours4.sh` |

### 从日志重建结果表

```bash
# 无需 GPU
bash experiments/collect_results.sh
```

## 4. 评估指标

### 官方指标计算

每次评估运行后自动生成官方指标表格：

```bash
python experiments/official_metrics.py --dump_dir logs/val_dumps/<exp>
```

输出文件：`results/official_<exp>.{md,tsv}`

### 成本-成功率前沿分析

```bash
python experiments/frontier.py --bench mind2web --tag ours
# -> results/frontier_mind2web_ours.md
```

生成成功 vs. 平均提示词 token 曲线，包含压缩比和 AUC。

## 5. 可配置参数（环境变量）

### 通用参数

| 参数 | 默认值 | 说明 |
|-----|-------|------|
| `BENCHMARKS` | - | 基准测试选择 |
| `MAX_STEPS` | 500 | 最大训练步数 |
| `EVAL_N` | 100 | 验证样本数（0=全部） |
| `ROLLOUT_BATCH_SIZE` | 8 |  rollout 批大小 |
| `ROLLOUT_N` | 4 |  rollout 数量 |
| `MODEL_PATH` | - | 模型路径 |

### Challenger 方法参数

| 参数 | 说明 |
|-----|------|
| `VARIANT` | 变体选择 (ours/ours_2/ours_3/ours_4) |
| `K_ROUNDS` | 课程轮数 |
| `SWEEP_N` | 预算 sweep 数量 |
| `SOLVER_STEPS` | Solver 训练步数 |
| `CHALLENGER_STEPS` | Challenger 训练步数 |
| `REWARD_DENSE` | 密集奖励模式 |

### 日志配置

```bash
# 添加 W&B 日志
export LOGGER=wandb
export WANDB_API_KEY=<your_key>
```

## 6. 项目结构

```
WebGUI_Code/
├── EasyR1/                 # verl 强化学习训练后端
│   └── verl/              # 核心训练框架
│       ├── trainer/       # PPO/GRPO 训练器
│       ├── workers/       # Actor/Critic/Reward worker
│       └── utils/         # 工具函数
├── benchmarks/            # 数据集下载器
│   ├── mind2web/
│   ├── android_control/
│   ├── omniact/
│   └── screenspot_pro/
├── data/                  # 数据集适配器
│   └── adapters/         # 各基准测试的数据格式转换
├── prompts/               # 提示词模板
│   ├── mind2web.py
│   ├── android_control.py
│   ├── omniact.py
│   └── screenspot_pro.py
├── rewards/               # 奖励函数
│   ├── mind2web_trajectory.py
│   ├── android_control.py
│   ├── omniact.py
│   └── screenspot_pro.py
├── rollout/               # 轨迹 rollout
│   └── trajectory_rollout.py
├── experiments/           # 实验脚本
│   ├── run_ours.sh
│   ├── run_baseline_*.sh
│   └── official_metrics.py
└── scripts/               # 训练引擎与工具
    ├── train_trajectory.sh
    └── eval_trajectory.sh
```

## 7. 冒烟测试

```bash
# 最小配置验证训练链路
MAX_STEPS=1 EVAL_N=8 BENCHMARK=mind2web bash scripts/train_trajectory.sh
```

## 8. 注意事项

- 🎮 **显存需求**: 推荐 ≥70GB VRAM（自动启用 FAST 配置文件）；24GB 显存会回退到 CPU offload 模式，速度较慢
- 📈 **动态批处理**: 轨迹 rollout 的每步行数可变，`worker.actor.global_batch_size` 必须保持为 1；通过提高 `ROLLOUT_BATCH_SIZE` 提升吞吐
- 💾 **检查点**: 保存至 `EasyR1/checkpoints/grpo_curriculum/`
- 🔧 **模型与数据**: 检查点不包含基座模型和数据，需按 §2 步骤下载

## 9. 许可证

本项目基于 Apache 2.0 许可证开源，详见各子模块 LICENSE 文件。