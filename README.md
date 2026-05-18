# Orthrus 双视角扩散推理加速 — 本地复现

> **Orthrus: Dual-View Diffusion for Qwen3 Inference Acceleration**
> 在自回归生成过程中周期性切换到扩散模式，一次性生成多个 token，实现推理加速。

## 📊 实验结果

| 测试项 | 自回归吞吐 | 扩散模式吞吐 | 加速比 | 时间节省 |
|--------|-----------|-------------|--------|---------|
| Short (256 tokens) | 112 tok/s | 156 tok/s | **1.39x** | 28.3% |
| Medium (512 tokens) | 128 tok/s | 173 tok/s | **1.35x** | 25.8% |
| Long (1024 tokens) | 124 tok/s | 166 tok/s | **1.34x** | 25.2% |

**综合平均加速比：1.36x**，显存开销增量 <2%

实验环境：RTX 4090 24GB · PyTorch 2.5.1 · Transformers 5.8.1 · bf16

## 📁 项目结构

```
orthrus-reproduce/
├── docker/
│   ├── Dockerfile            # 容器化环境构建
│   └── docker-compose.yml    # Docker Compose 一键运行
├── models/                    # Orthrus-Qwen3-1.7B 模型权重
│   ├── config.json
│   ├── modeling_orthrus.py
│   ├── model.safetensors      # ~3.4GB
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── generation_config.json
├── scripts/
│   ├── benchmark.py           # 核心 benchmark：AR vs Diffusion 对比
│   └── download_model.py      # 从 hf-mirror 下载模型
├── results/                   # 实验结果输出（JSON）
│   ├── benchmark_results_*.json
│   └── benchmark_summary_*.json
├── requirements.txt
├── run.sh                     # 一键运行脚本（Docker + 本地回退）
└── README.md
```

## 🚀 快速开始

### 前置条件

- **GPU**：NVIDIA GPU（推荐 24GB+ VRAM，如 RTX 4090）
- **NVIDIA 驱动**：支持 CUDA 12.x
- 二选一：**Docker + NVIDIA Container Toolkit** 或 **Python 3.11+**

### 方式一：Docker 容器化运行（推荐）

#### 1. 拉取镜像

已推送至阿里云容器镜像仓库：

```bash
docker login --username=zhaokaiy registry.cn-beijing.aliyuncs.com
docker pull registry.cn-beijing.aliyuncs.com/sadcup/orthrus-benchmark:latest
```

#### 2. 准备模型文件

```bash
# 下载 Orthrus-Qwen3-1.7B 模型到 models/ 目录
mkdir -p models
python scripts/download_model.py
```

> 模型 ~3.4GB，来自 [hf-mirror.com/chiennv/Orthrus-Qwen3-1.7B](https://hf-mirror.com/chiennv/Orthrus-Qwen3-1.7B)，支持断点续传。

#### 3. 运行 Benchmark

```bash
docker run --rm --gpus all \
    -v "$(pwd)/results:/app/results" \
    -v "$(pwd)/models:/app/models:ro" \
    -v "$(pwd)/scripts:/app/scripts:ro" \
    --shm-size=8g \
    registry.cn-beijing.aliyuncs.com/sadcup/orthrus-benchmark:latest
```

或使用 Docker Compose：

```bash
cd docker
docker compose up --build
```

### 方式二：本地直接运行

#### 1. 克隆并准备环境

```bash
git clone https://github.com/sadcup/orthrus-demo.git
cd orthrus-demo

python3 -m venv .venv
source .venv/bin/activate

# 安装依赖（使用 uv 加速安装）
pip install torch>=2.5.0 transformers>=4.46.0 accelerate>=1.0.0 numpy safetensors huggingface-hub psutil
```

#### 2. 下载模型

```bash
python scripts/download_model.py
```

#### 3. 运行 Benchmark

```bash
python scripts/benchmark.py
```

### 方式三：一键脚本

```bash
# 自动检查 GPU、Docker、下载模型、构建镜像并运行
# Docker 不可用时自动回退到本地运行
bash run.sh
```

## 🔬 实验说明

### Benchmark 设计

`scripts/benchmark.py` 对同一模型分别以两种模式运行：

| 模式 | 说明 |
|------|------|
| **Autoregressive (AR)** | 标准逐 token 自回归生成 |
| **Diffusion** | Orthrus 双视角扩散，一次性生成多个 token |

每个模式测试 3 种不同长度和难度的 Prompt：

| 类型 | Prompt 内容 | 生成长度 |
|------|------------|---------|
| Short | 解释注意力机制 | 256 tokens |
| Medium | 编写二叉树 Python 程序 | 512 tokens |
| Long | 分布式系统架构设计 | 1024 tokens |

### 对比指标

- **吞吐量（tokens/sec）**：每秒生成的 token 数量
- **端到端延迟**：从开始到生成完成的总时间
- **显存峰值占用**：GPU 显存使用量

### 结果输出

运行结果保存在 `results/` 目录：

- `benchmark_results_*.json` — 每条测试的详细数据（生成文本预览、耗时、显存等）
- `benchmark_summary_*.json` — 汇总对比（加速比、时间节省百分比、显存增量）

## 🛠️ 已知问题与修复

本项目在复现过程中修复了以下兼容性问题：

| 问题 | 原因 | 修复 |
|------|------|------|
| `Path.mkdir(exist=...)` 报错 | `exist` 参数不存在 | 改为 `parents=True, exist_ok=True` |
| `total_mem` 属性错误 | PyTorch API 变更 | 改为 `total_memory` |
| Chat template 缺失 | 模型 tokenizer 未内置模板 | 自动注入 Qwen3 模板 |
| `BatchEncoding` 返回值 | `apply_chat_template` 返回对象而非 tensor | 提取 `.input_ids` |
| 路径硬编码 `/app/` | Docker 挂载路径，本地无法运行 | 改为 `Path(__file__).parent.parent` 相对路径 |

## 🐳 Docker 镜像

| 字段 | 值 |
|------|-----|
| 仓库 | `registry.cn-beijing.aliyuncs.com/sadcup/orthrus-benchmark:latest` |
| 大小 | ~14.2 GB |
| 基础镜像 | `nvidia/cuda:12.9.0-runtime-ubuntu24.04` |
| Python | 3.12 (system) + uv |
| PyTorch | 2.12.0 + cu13 |
| Transformers | 5.8.1 |

### 手动构建

```bash
docker build -t orthrus-benchmark:latest -f docker/Dockerfile .

# 推送至 ACR
docker tag orthrus-benchmark:latest registry.cn-beijing.aliyuncs.com/sadcup/orthrus-benchmark:latest
docker push registry.cn-beijing.aliyuncs.com/sadcup/orthrus-benchmark:latest
```

## 📚 参考

- **论文**: [Orthrus: Dual-View Diffusion for Inference Acceleration](https://github.com/chiennv/orthrus)
- **模型**: [chiennv/Orthrus-Qwen3-1.7B](https://huggingface.co/chiennv/Orthrus-Qwen3-1.7B)
- **HuggingFace Mirror**: [hf-mirror.com](https://hf-mirror.com)
