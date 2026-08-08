# WebGUI_Code 模型与 Benchmark 下载说明书

换机器后按本文操作，可下载 **基座模型 Qwen2.5-VL-3B-Instruct** 以及四个 benchmark（Mind2Web / AndroidControl / OmniACT / ScreenSpot-Pro）到与训练配置一致的路径。

---

## 0. 前置条件

### 环境

```bash
# 1) 激活 conda 环境（若 conda activate 报错，先执行 conda init bash && source ~/.bashrc）
conda activate web_gui   # 或你自己的环境名

# 2) 安装下载依赖
pip install huggingface_hub

# 3) 进入仓库根目录
cd /path/to/WebGUI_Code
```

### 国内机器必做：HuggingFace 镜像 + 关闭 XET

直连 `huggingface.co` 常会失败（`Cannot assign requested address`）。下载**大模型权重**时还可能遇到：

```
RuntimeError: ... cas-server.xethub.hf.co ... 401 Unauthorized
```

这是 HuggingFace **XET 加速通道**在国内不可用。Benchmark 与小文件一般只需镜像；**下 Qwen 模型必须同时关闭 XET**。

**每次下载前**执行（或写入 `~/.bashrc`）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
```

一劳永逸：

```bash
cat >> ~/.bashrc <<'EOF'
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
EOF
source ~/.bashrc
```

### 磁盘空间

| 资源 | 约占用 | 说明 |
|------|--------|------|
| **Qwen2.5-VL-3B-Instruct** | **7.5 GB** | 基座模型，safetensors 分片 |
| Mind2Web | **13 GB** | 含 `test.zip`，解压后可删 zip 省约 2 GB |
| AndroidControl | **0.5 GB** | HF 解析版，无 PNG 截图 |
| OmniACT | **0.9 GB** | 含 `data.zip` + `annotation.zip` |
| ScreenSpot-Pro | **3.4 GB** | 高分辨率截图 |
| **Benchmark 合计** | **~18 GB** | |
| **模型 + Benchmark 总计** | **~26 GB** | 建议预留 **30 GB+** |

### 数据放哪

项目配置默认读 **仓库内** `data/`（相对 `EasyR1/` 为 `../data/...`）。

**方案 A（推荐，简单）**：直接下到仓库里

```bash
# 下文命令不改 --out 时，默认就是 data/<BenchmarkName>
```

**方案 B（AutoDL 等大容量数据盘）**：下到数据盘再软链

```bash
export DATA_DISK=/root/autodl-tmp   # 按你的机器改（数据盘根目录）

mkdir -p "$DATA_DISK/data" "$DATA_DISK/models/Qwen"
ln -sfn "$DATA_DISK/data/Mind2Web"         data/Mind2Web
ln -sfn "$DATA_DISK/data/AndroidControl"   data/AndroidControl
ln -sfn "$DATA_DISK/data/omniact"          data/omniact
ln -sfn "$DATA_DISK/data/ScreenSpot-Pro"   data/ScreenSpot-Pro
ln -sfn "$DATA_DISK/models/Qwen/Qwen2.5-VL-3B-Instruct" \
       models/Qwen/Qwen2.5-VL-3B-Instruct
```

模型默认路径见 `scripts/env_defaults.sh`：`MODEL_PATH=../models/Qwen/Qwen2.5-VL-3B-Instruct`（相对 EasyR1 目录）。

---

## 1. Qwen2.5-VL-3B-Instruct（基座模型）

**来源**：`Qwen/Qwen2.5-VL-3B-Instruct`（HuggingFace）  
**训练配置**：`MODEL_PATH` → `models/Qwen/Qwen2.5-VL-3B-Instruct`（仓库根目录下）

### 下载

在**仓库根目录**执行（推荐）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

cd /path/to/WebGUI_Code
mkdir -p models/Qwen

hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir models/Qwen/Qwen2.5-VL-3B-Instruct
```

或一行（避免忘记 `export`）：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir /path/to/WebGUI_Code/models/Qwen/Qwen2.5-VL-3B-Instruct
```

数据盘示例：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir /root/autodl-tmp/models/Qwen/Qwen2.5-VL-3B-Instruct

ln -sfn /root/autodl-tmp/models/Qwen/Qwen2.5-VL-3B-Instruct \
  /path/to/WebGUI_Code/models/Qwen/Qwen2.5-VL-3B-Instruct
```

若上次下载中途失败，先清掉残缺目录再重试：

```bash
rm -rf models/Qwen/Qwen2.5-VL-3B-Instruct
```

备选 CLI（与 `hf download` 等价）：

```bash
huggingface-cli download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir models/Qwen/Qwen2.5-VL-3B-Instruct
```

### 期望目录结构

```
models/Qwen/Qwen2.5-VL-3B-Instruct/
├── config.json
├── generation_config.json
├── preprocessor_config.json
├── tokenizer.json
├── merges.txt
├── vocab.json
├── model-00001-of-00002.safetensors   # 大文件
├── model-00002-of-00002.safetensors
├── model.safetensors.index.json
└── ...
```

### 验证

```bash
ls -lh models/Qwen/Qwen2.5-VL-3B-Instruct/*.safetensors
du -sh models/Qwen/Qwen2.5-VL-3B-Instruct
```

期望：目录总大小约 **7.5 GB**，存在 2 个 `model-*-of-00002.safetensors` 分片。

---

## 2. 一键下载 Benchmark（四条一起）

```bash
export HF_ENDPOINT=https://hf-mirror.com
conda activate web_gui
cd /path/to/WebGUI_Code

bash scripts/download_all_benchmarks.sh
```

脚本会依次调用四个 `benchmarks/*/download_*.py`，最后跑 `scripts/verify_all_benchmarks.sh`。

**注意**：在国内，ScreenSpot-Pro 的一键脚本可能因 `.DS_Store` 403 失败；若失败，见 [§6 ScreenSpot-Pro 备用命令](#6-screenspot-pro)。

自定义输出目录（例如数据盘）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
MIND2WEB_OUT=/root/autodl-tmp/data/Mind2Web \
ANDROID_CONTROL_OUT=/root/autodl-tmp/data/AndroidControl \
OMNIACT_OUT=/root/autodl-tmp/data/omniact \
SCREENSPOT_PRO_OUT=/root/autodl-tmp/data/ScreenSpot-Pro \
bash scripts/download_all_benchmarks.sh
```

---

## 3. Mind2Web

**来源**：`osunlp/Mind2Web`（HuggingFace）  
**训练配置**：`data_path: ../data/Mind2Web/data`，`score_file: ../data/Mind2Web/src/scores_all_data.pkl`

### 下载

```bash
export HF_ENDPOINT=https://hf-mirror.com
python benchmarks/mind2web/download_mind2web.py --out data/Mind2Web
```

数据盘示例：

```bash
python benchmarks/mind2web/download_mind2web.py --out /root/autodl-tmp/data/Mind2Web
```

`test.zip` 解压密码为 **`mind2web`**（脚本内置，无需手输）。

### 期望目录结构

```
data/Mind2Web/
├── data/
│   ├── train/           # train_0.json … train_10.json（11 个文件）
│   ├── test_task/       # 3 个 JSON
│   ├── test_website/    # 2 个 JSON
│   └── test_domain/     # 10 个 JSON
├── src/
│   └── scores_all_data.pkl
├── test.zip             # 可选：验证通过后删除以省空间
└── README.md
```

### 验证

```bash
python benchmarks/mind2web/download_mind2web.py --verify-only data/Mind2Web
```

期望：`data/train` 有 11 个 json，`test_*` 目录各有对应数量，`src/scores_all_data.pkl` 存在。

---

## 4. AndroidControl

**来源**：`HarrytheOrange/parsed_AndroidControl`（HuggingFace 解析镜像）  
**训练配置**：`data_path: ../data/AndroidControl`

### 下载

```bash
export HF_ENDPOINT=https://hf-mirror.com
python benchmarks/android_control/download_android_control.py \
  --route hf \
  --out data/AndroidControl
```

`--route hf` 会自动拉取 `parsed_android_control.jsonl`、`all_forest_dict.zip`，以及官方 `splits.json`。

### 期望目录结构

```
data/AndroidControl/
├── parsed_android_control.jsonl   # 15283 条 episode
├── all_forest_dict.zip            # a11y 树（按步懒加载）
├── splits.json                    # train/val/test 划分（按 episode_id）
└── README.md
```

**说明**：HF 镜像**不含 PNG 截图**（jsonl 里只有 `screenshots_path` 占位路径）。当前 WebGUI_Code adapter 用 **a11y tree + 文本**，不依赖截图，训练可正常进行。

**划分方式**：`train_files` 与 `val_files` 都指向同一 jsonl；adapter 根据 `splits.json` + `hf_split` 过滤，不会 train/val 重叠。

### 验证

```bash
python benchmarks/android_control/download_android_control.py \
  --inspect data/AndroidControl
```

### 其他下载方式（一般不需要）

```bash
# 仅官方划分文件
python benchmarks/android_control/download_android_control.py --route splits --out data/AndroidControl

# 原始 GCS TFRecord（需 gsutil + tensorflow，国内较慢）
python benchmarks/android_control/download_android_control.py --route gcs --out data/AndroidControl
```

---

## 5. OmniACT

**来源**：`Writer/omniact`（HuggingFace）  
**训练配置**：`data_path: ../data/omniact`，`train_files: train.json`，`val_files: val.json`

### 下载

```bash
export HF_ENDPOINT=https://hf-mirror.com
python benchmarks/omniact/download_omniact.py --out-dir data/omniact
```

脚本会下载索引 JSON、`data.zip`、`annotation.zip` 并自动解压。

### 期望目录结构

```
data/omniact/
├── train.json / val.json / test.json
├── combined.json
├── data/              # 截图 + 任务 txt + box 元数据
├── annotation/        # 边界框标注
├── eval.py
├── data.zip           # 可选：解压后删除
└── annotation.zip
```

### 验证

```bash
python benchmarks/omniact/download_omniact.py --verify-only data/omniact
```

### 可选：OCR / 颜色 / 图标检测特征

```bash
python benchmarks/omniact/download_omniact.py --out-dir data/omniact --include-optional
```

---

## 6. ScreenSpot-Pro

**来源**：`likaixin/ScreenSpot-Pro`（主源），备用 `Voxel51/ScreenSpot-Pro`  
**训练配置**：`data_path: ../data/ScreenSpot-Pro`  
**性质**：纯评测 benchmark（视觉 grounding），一般不用于训练。

### 方式 A：项目脚本（海外或网络稳定时）

```bash
export HF_ENDPOINT=https://hf-mirror.com
python benchmarks/screenspot_pro/download_screenspot_pro.py \
  --route hf \
  --out data/ScreenSpot-Pro
```

失败可换备用源：

```bash
python benchmarks/screenspot_pro/download_screenspot_pro.py \
  --route hf-fallback \
  --out data/ScreenSpot-Pro
```

### 方式 B：国内推荐（跳过 .DS_Store，已验证）

默认 `snapshot_download` 可能因仓库内 `.DS_Store` 返回 403 而失败，用下面命令：

```bash
export HF_ENDPOINT=https://hf-mirror.com
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='likaixin/ScreenSpot-Pro',
    repo_type='dataset',
    local_dir='data/ScreenSpot-Pro',   # 或绝对路径
    ignore_patterns=['.DS_Store', '**/.DS_Store'],
    max_workers=4,
)
print('done')
"
```

### 期望目录结构

```
data/ScreenSpot-Pro/
├── annotations/       # 按应用划分的 *.json（约 1581 条）
├── images/              # 高分辨率截图
├── eval.yaml
└── README.md
```

### 验证

```bash
python benchmarks/screenspot_pro/download_screenspot_pro.py \
  --verify-only data/ScreenSpot-Pro
```

确认 `bbox` 为 `[x1, y1, x2, y2]`（xyxy 像素坐标）。

---

## 7. 全部验证

```bash
bash scripts/verify_all_benchmarks.sh
```

或指定目录：

```bash
MIND2WEB_OUT=/root/autodl-tmp/data/Mind2Web \
ANDROID_CONTROL_OUT=/root/autodl-tmp/data/AndroidControl \
OMNIACT_OUT=/root/autodl-tmp/data/omniact \
SCREENSPOT_PRO_OUT=/root/autodl-tmp/data/ScreenSpot-Pro \
bash scripts/verify_all_benchmarks.sh
```

---

## 8. 与训练配置的对应关系

| 资源 | 配置项 | 路径（相对 EasyR1） |
|------|--------|---------------------|
| **Qwen2.5-VL-3B-Instruct** | `MODEL_PATH` | `../models/Qwen/Qwen2.5-VL-3B-Instruct` |
| Mind2Web | `data_path` | `../data/Mind2Web/data` |
| AndroidControl | `data_path` | `../data/AndroidControl` |
| OmniACT | `data_path` | `../data/omniact` |
| ScreenSpot-Pro | `data_path` | `../data/ScreenSpot-Pro` |

| Benchmark | `dataset_type` | 划分方式 |
|-----------|----------------|----------|
| Mind2Web | `mind2web_trajectory` | `train/train_0.json` / `test_task/test_task_0.json` |
| AndroidControl | `android_control` | 同一 jsonl + `splits.json` |
| OmniACT | `omniact` | `train.json` / `val.json` |
| ScreenSpot-Pro | `screenspot_pro` | `annotations/*.json` |

路径均相对 **EasyR1 工作目录**；若使用软链，只要 `WebGUI_Code/models/` 与 `data/` 下能看到上述目录即可。

---

## 9. 常见问题

| 现象 | 处理 |
|------|------|
| `CondaError: Run 'conda init' before 'conda activate'` | `conda init bash && source ~/.bashrc` |
| `Cannot assign requested address` / HF 超时 | `export HF_ENDPOINT=https://hf-mirror.com` |
| `cas-server.xethub.hf.co` **401 Unauthorized**（下模型时） | `export HF_HUB_DISABLE_XET=1`，并清残缺目录后重下 |
| `--out../../ path` 报错 | `--out` 与路径之间**必须有空格** |
| AndroidControl 命令无输出很久 | 正常，`snapshot_download` 大文件时较慢；确认已设镜像 |
| ScreenSpot-Pro 403 Forbidden `.DS_Store` | 用 [§6 方式 B](#方式-b国内推荐跳过-ds_store已验证) |
| Mind2Web `test.zip` 解压失败 | 密码为 `mind2web`；或 `--password mind2web` |
| 磁盘不足 | 优先删 `test.zip`、`data.zip`、`annotation.zip`；模型与数据放数据盘 + 软链 |

---

## 10. 换机快速清单（复制执行）

```bash
# === 环境 ===
conda activate web_gui
pip install huggingface_hub
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

# === 代码 ===
cd /path/to/WebGUI_Code

# === 可选：数据盘软链（AutoDL 示例）===
# export DATA_DISK=/root/autodl-tmp
# mkdir -p "$DATA_DISK/data" "$DATA_DISK/models/Qwen"
# for d in Mind2Web AndroidControl omniact ScreenSpot-Pro; do
#   ln -sfn "$DATA_DISK/data/$d" "data/$d"
# done
# ln -sfn "$DATA_DISK/models/Qwen/Qwen2.5-VL-3B-Instruct" \
#        models/Qwen/Qwen2.5-VL-3B-Instruct

# === 1) 基座模型（约 7.5GB，10–30 分钟）===
mkdir -p models/Qwen
hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --local-dir models/Qwen/Qwen2.5-VL-3B-Instruct

# === 2) 四个 Benchmark（约 18GB，20–60 分钟）===
bash scripts/download_all_benchmarks.sh

# 若 ScreenSpot-Pro 失败，单独执行 §6 方式 B 后再次 verify

# === 验证 ===
du -sh models/Qwen/Qwen2.5-VL-3B-Instruct
bash scripts/verify_all_benchmarks.sh
```

---

## 11. 参考链接

| 资源 | 上游 |
|------|------|
| **Qwen2.5-VL-3B-Instruct** | https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct |
| Mind2Web | https://huggingface.co/datasets/osunlp/Mind2Web |
| AndroidControl | https://huggingface.co/datasets/HarrytheOrange/parsed_AndroidControl |
| OmniACT | https://huggingface.co/datasets/Writer/omniact |
| ScreenSpot-Pro | https://huggingface.co/datasets/likaixin/ScreenSpot-Pro |

Benchmark 项目内下载脚本：`benchmarks/*/download_*.py`
