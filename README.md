# 基于 DDP 与 ZeRO 的分布式训练系统设计与实现

本仓库提供同名课程论文的实验代码。项目在合成词元序列上训练 FP32 Decoder-only Transformer，比较单卡 AdamW、双卡 DDP + AdamW 和双卡 DDP + ZeRO-1。实验关注固定每卡批量时的吞吐量，以及优化器状态分片对显存和单步耗时的影响。ZeRO-2 和 ZeRO-3 纳入理论分析。运行无需下载数据集或预训练权重。

## 复现实验

在仓库根目录创建 Python 3.12 虚拟环境，再按下方对应环境安装依赖。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 双 GPU 实验

论文实验使用 Linux、两张 RTX 4090 和 PyTorch 2.8.0（CUDA 12.8，NCCL）。[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/#v280)

```bash
python -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0,1 bash run_exp.sh
```

默认模型约有 4,000 万个参数，每卡每步处理 16 条长度为 128 的序列。每种策略独立运行 3 次，每次预热 20 步、测量 100 步。其他配置见 `bash run_exp.sh --help`。

### CPU 验证

CPU 套件使用小模型验证训练流程、优化器状态分片，以及 DDP 和 ZeRO-1 的数值一致性。运行需要 PyTorch 的 Gloo 后端和本机回环网络。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash run_exp.sh --cpu
```

## 结果与图表

每次运行在 `results/runs/` 下创建独立目录。目录中的 `raw/` 保存训练日志和分布式权重快照，`summary/` 保存汇总表，`figures/` 保存 GPU 实验图。数值一致性检查失败时，脚本会先写完汇总和图表，再以非零状态退出。逐步损失与最终参数的比较结果见该次运行的 `summary/pairs.csv`。

运行 `python theoretical_analysis.py` 可生成理论分析的 CSV、图表和示意图。实验数据与图表均在运行时生成。
