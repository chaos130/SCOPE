# WebGUI_Code + EasyR1 环境配置说明书（含踩坑记录）

本文记录在一台全新机器上从零配置 `WebGUI_Code` / `EasyR1(verl)` 训练环境的完整步骤，
以及国内网络下最容易卡住的两个环节（flash-attn 安装、huggingface-hub 版本冲突）的解决办法。

> 参考环境：AutoDL 容器 · NVIDIA A800 80GB (sm_80) · Python 3.10 · torch 2.8.0+cu128 · vLLM 0.11.0

---

## 0. 先摸清机器信息（决定后面选哪个 flash-attn wheel）

```bash
# GPU 型号 + 计算能力（compute_cap）
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
# 例：NVIDIA A800 80GB PCIe, 8.0, 81920 MiB   -> 架构 sm_80

# 系统 gcc（vLLM/flashinfer JIT 需要 gcc >= 9）
gcc --version | head -1
```

记下三件事，后面要用：
- **GPU 架构**（compute_cap）：A800/A100 = `8.0`，RTX 30xx = `8.6`，H100 = `9.0`，RTX 40xx = `8.9`，Blackwell = `12.0`
- **显存**：≥70GB 走 FAST профиль（无 CPU offload），24GB 走 SLOW профиль
- **CUDA 版本**：`nvcc --version` 或 torch 自带（`torch2.8.0+cu128` 表示 cu12.8）

---

## 1. 创建并激活 conda 环境

```bash
# 若 conda 没初始化，会报 "Run 'conda init' before 'conda activate'"
# 临时方案（当前 shell 生效）：
source /root/miniconda3/etc/profile.d/conda.sh

# 永久方案（新终端自动可用 conda activate）：
conda init bash && source ~/.bashrc

# 创建环境（Python 3.10）
conda create -y -n web_gui python=3.10
conda activate web_gui
```

> ⚠️ 每次新开终端都要先 `conda activate web_gui`。

---

## 2. 安装核心依赖（版本对齐 EasyR1 官方 Docker）

**顺序很重要**：必须先装好 `torch`，否则后面 flash-attn 编译会报 `ModuleNotFoundError: No module named 'torch'`。

```bash
cd <repo>/WebGUI_Code       # 例：/root/autodl-tmp/code/WebGUI_Code
pip install --upgrade pip

# 可选：设为国内 pip 镜像（只对 PyPI 上的包有效，对 github release 附件无效！）
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

pip install \
  "vllm==0.11.0" "torch==2.8.0" "torchvision==0.23.0" "torchaudio==2.8.0" \
  "transformers>=4.54.0,<5.0.0" "ray[default]" \
  accelerate "datasets<4.0" peft hf-transfer \
  "numpy<2.0.0" "pyarrow>=15.0.0" \
  tensordict torchdata codetiming omegaconf pandas pillow \
  pylatexenc wandb liger-kernel mathruler einops qwen-vl-utils lxml pytest
```

> 注意 `datasets<4.0`：datasets 5.x 会强拉 `huggingface-hub>=1.0`，与 transformers 冲突（见第 5 节）。

---

## 3. 安装 flash-attn（最容易卡住的一步）

flash-attn 是 github release 的**预编译 wheel**（约 244MB），国内 pip 镜像**不镜像 github 附件**，所以 `-i` 换源对它无效。

### 3.1 先确定要哪个 wheel（四个参数必须匹配）

```bash
python - <<'EOF'
import torch, sys
print("torch     :", torch.__version__)                       # -> torch2.8
print("python tag: cp%d%d" % sys.version_info[:2])            # -> cp310
print("cxx11 abi :", "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")
print("cuda      :", torch.version.cuda)                       # -> cu12
EOF
```

wheel 文件名格式：
```
flash_attn-<FA_VER>+cu12torch<T>cxx11abi<ABI>-<PY>-<PY>-linux_x86_64.whl
例：flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
```

### 3.2 【推荐】用 hf-mirror 下预编译 wheel（国内快，10+MB/s）

有人把全套 wheel 镜像到了 HuggingFace 仓库 `strangertoolshf/flash_attention_2_wheelhouse`，
走 **hf-mirror.com** 下载又快又稳。按你的四个参数拼路径：

```bash
cd <repo>/WebGUI_Code/logs
export HF_ENDPOINT=https://hf-mirror.com

# 下面这条是 torch2.8 / cu12 / abiTRUE / cp310 的组合，按需替换 torchX.Y / abiXXX / cpXXX
WHL=flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
wget "https://hf-mirror.com/strangertoolshf/flash_attention_2_wheelhouse/resolve/main/wheelhouse-flash_attn-2.8.3/linux_x86_64/torch2.8/cu12/abiTRUE/cp310/${WHL}" -O "$WHL"

# ★ 关键：装之前先校验文件完整（避免装到下坏的残file报 zlib error）
ls -lh "$WHL"                                  # 应约 244M
python -c "import zipfile,sys; z=zipfile.ZipFile('$WHL'); print('bad:', z.testzip())"   # 应输出 bad: None

pip install "./$WHL"
```

> 路径规则：`.../wheelhouse-flash_attn-2.8.3/linux_x86_64/torch<T>/cu12/abi<ABI>/<PY>/<文件名>`

### 3.3 常见错误与对策

| 现象 | 原因 | 对策 |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` | 编译期缺 torch | 先装 torch（第 2 节），再装 flash-attn |
| `zlib.error: Error -3 ... invalid code lengths` | wheel 没下完整/被 `wget -c` 跨源接串损坏 | `rm` 残file，重下，装前用 `zipfile.testzip()` 校验 |
| GitHub 直连 74KB/s 巨慢 | github release 附件国内慢 | 改用 hf-mirror（3.2）；别指望 pip 镜像 |
| `Remote end closed connection` | 直连中断 | 同上，用 hf-mirror |

### 3.4 【下策】从源码编译（仅当找不到匹配 wheel 时）

⚠️ **不要直接用仓库里的 `scripts/_build_flash_attn.sh`**——它把 conda 环境名写死成 `fa-build` / `agent`、
架构写死 `sm_120`，在别的机器上一定 `rc=127`。要编译请手动：

```bash
conda activate web_gui
conda install -y -c nvidia cuda-nvcc=12.8 cuda-cudart-dev=12.8   # 装 nvcc 工具链

cd <repo>/WebGUI_Code/logs
git clone --depth 1 --branch v2.8.3 https://github.com/Dao-AILab/flash-attention flash-attention-src
cd flash-attention-src
git submodule update --init --recursive        # 必须！需要 csrc/cutlass 子模块

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.0"              # ← 改成你的 GPU 架构（A800=8.0）
export MAX_JOBS=16 FLASH_ATTENTION_FORCE_BUILD=TRUE
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"

pip install . --no-build-isolation --no-deps -v   # 约 30-60 分钟
```

> 注意：源码编译同样依赖 github（拉 cutlass 子模块），国内也慢，所以优先用 3.2 的预编译 wheel。

---

## 4. 安装 EasyR1 (verl) 本体

必须用 `--no-deps`，避免覆盖上面精心装好的 torch/vLLM 版本（否则会重新触发 flash-attn 编译）。

```bash
cd <repo>/WebGUI_Code
pip install -r requirements-framework.txt          # 只有 lxml 等少量依赖
pip install -e EasyR1 --no-deps                     # 注册 verl 包（editable）
pip install lxml pytest einops hf_transfer qwen-vl-utils
```

> 报 `EasyR1 is not a valid editable requirement` / `No such file` = **当前目录不对**，要在 `WebGUI_Code/` 下执行。

---

## 5. 修复 huggingface-hub 版本冲突（第二大坑）

`transformers` / `peft` / `datasets` 都要求 `huggingface-hub>=0.34.0,<1.0`，
但 pip 常把 hub 装成最新的 `1.22.0`，导致导入报错：

```
ImportError: huggingface-hub>=0.34.0,<1.0 is required ... but found huggingface-hub==1.22.0
```

**正确修法：先卸载再钉精确版本**（`--force-reinstall` 配镜像有时会失效，务必先 uninstall）：

```bash
pip uninstall -y huggingface_hub huggingface-hub
pip install "huggingface-hub==0.35.3" --no-deps -i https://pypi.tuna.tsinghua.edu.cn/simple

# 立刻确认版本（必须是 0.35.3，不要马上 import transformers）
python -c "import huggingface_hub; print('hub =', huggingface_hub.__version__)"
```

> `0.35.3` 是 0.x 最后一版，同时满足 transformers 4.57 / peft / datasets / vLLM 0.11。

---

## 6. 一键验证环境

```bash
conda activate web_gui
python - <<'EOF'
import importlib, importlib.metadata as m
mods = {
 "torch":"torch","torchvision":"torchvision","torchaudio":"torchaudio",
 "vllm":"vllm","ray":"ray","transformers":"transformers","flash_attn":"flash-attn",
 "accelerate":"accelerate","datasets":"datasets","peft":"peft","tensordict":"tensordict",
 "torchdata":"torchdata","codetiming":"codetiming","omegaconf":"omegaconf","pandas":"pandas",
 "PIL":"pillow","pyarrow":"pyarrow","pylatexenc":"pylatexenc","qwen_vl_utils":"qwen-vl-utils",
 "wandb":"wandb","liger_kernel":"liger-kernel","mathruler":"mathruler","einops":"einops",
 "lxml":"lxml","numpy":"numpy","verl":"verl","huggingface_hub":"huggingface-hub",
 "hf_transfer":"hf-transfer","pytest":"pytest",
}
ok, miss = [], []
for imp, dist in mods.items():
    try:
        importlib.import_module(imp)
        try: v=m.version(dist)
        except Exception: v="?"
        ok.append(f"  [OK]   {dist}=={v}")
    except Exception as e:
        miss.append(f"  [MISS] {dist}  ({type(e).__name__}: {e})")
print("=== 已安装 ==="); print("\n".join(ok))
print("\n=== 缺失/导入失败 ==="); print("\n".join(miss) if miss else "  (无)")
import torch
print("\ntorch:", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "| gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "n/a")
EOF
```

**目标状态**（本参考环境实测通过）：

```
torch 2.8.0+cu128 · torchvision 0.23.0 · torchaudio 2.8.0
vllm 0.11.0 · ray 2.56.0 · flash-attn 2.8.3
transformers 4.57.6 · datasets 3.6.0 · peft 0.19.1 · huggingface-hub 0.35.3
verl 0.3.3.dev0
cuda: True · gpu: NVIDIA A800 80GB PCIe
```

---

## 7. 下载模型/数据并冒烟测试

```bash
cd <repo>/WebGUI_Code
export HF_ENDPOINT=https://hf-mirror.com

# 基座模型 (~7.5GB)
hf download Qwen/Qwen2.5-VL-3B-Instruct --local-dir models/Qwen/Qwen2.5-VL-3B-Instruct
# benchmarks (~9GB)
bash scripts/download_all_benchmarks.sh && bash scripts/verify_all_benchmarks.sh

# 最小步数冒烟测试（验证整条训练链路）
MAX_STEPS=1 EVAL_N=8 BENCHMARK=mind2web LOGGER='["console"]' bash scripts/train_trajectory.sh
```

路径默认在 `scripts/env_defaults.sh` 里（仓库相对的 `models/`、`data/`）。
`RAY_TMPDIR` 必须是短路径（默认 `/tmp/ray_*`），否则 Ray 的 AF_UNIX socket 路径超过 ~107 字符会启动超时。

---

## 附：核心避坑清单（TL;DR）

1. **顺序**：先 `torch` → 再 `flash-attn` → 最后 `EasyR1 --no-deps`。
2. **flash-attn**：github 慢，用 **hf-mirror** 下预编译 wheel；装前 `zipfile.testzip()` 校验完整性。
3. **wheel 四参数**必须匹配：`torchX.Y` / `cu12` / `abiTRUE|FALSE`（查 `_GLIBCXX_USE_CXX11_ABI`）/ `cpXXX`。
4. **别用 `scripts/_build_flash_attn.sh`**（写死了别的机器的环境名和架构）。
5. **huggingface-hub** 必须 `<1.0`：`uninstall` 后 `pip install huggingface-hub==0.35.3 --no-deps`。
6. **datasets<4.0**，否则强拉 hub 1.x。
7. **pip 国内镜像只对 PyPI 包有效**，对 github release 附件（如 flash-attn wheel）无效。
8. 命令要在 `WebGUI_Code/` 目录下执行；新终端先 `conda activate web_gui`。
