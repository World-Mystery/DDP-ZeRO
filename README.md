# 基于 DDP 与 ZeRO 的分布式训练系统设计与实现

[课程论文](report/report.md)。项目训练同一个 FP32 Decoder-only Transformer，比较单卡 AdamW、DDP + AdamW、DDP + ZeroRedundancyOptimizer（AdamW）。训练使用合成 token 序列和下一 token 预测，无需外部数据集或模型权重。ZeRO-2 和 ZeRO-3 收录在理论分析中。

## 本地 CPU 验证

推荐使用 Python 3.12。在仓库根目录执行以下命令。PyTorch 需要包含 Gloo 后端，运行环境需要允许本机回环 TCP。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
bash run_exp.sh --cpu
python theoretical_analysis.py
```

模型测试检查因果掩码和下一 token 标签。CPU 套件默认使用 2 层、32 维、4 头的小模型，每进程处理 4 条长度为 16 的序列。它分别执行单进程 AdamW、双进程 DDP 和双进程 ZeRO-1，验证副本一致性、优化器状态分片及跨策略的损失与最终参数。设置 `REPEATS=2` 可独立运行两轮。CUDA 显存字段在 JSON 中为 `null`，在 CSV 中为空。[本机验证记录](results/cpu_validation.json)

## Linux 双 GPU 实验

先运行 `nvidia-smi` 检查驱动和空闲显存。以下命令以 PyTorch 2.8.0 的 CUDA 12.6 wheel 为例，根据服务器驱动选择[兼容的官方 CUDA wheel](https://docs.pytorch.org/get-started/previous-versions/)。先从 PyTorch 的 CUDA 索引安装 `torch`，再通过通常的 Python 软件包索引安装其余依赖。

```bash
nvidia-smi
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0,1 python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count(), torch.distributed.is_nccl_available())'
CUDA_VISIBLE_DEVICES=0,1 bash run_exp.sh
```

GPU 套件默认运行 9 次独立训练，依次为单卡 AdamW、双卡 DDP、双卡 DDP + ZeRO-1 各 3 次。单卡使用首张可见 GPU，双卡 DDP 结果由两组实验共享。默认模型有 12 个解码块、512 维隐藏状态、8 个注意力头，词表大小为 2,048，共 39,992,320 个参数。每卡批量为 16 条序列，每条序列含 128 个输入 token。预热 20 步，正式测量 100 步。默认模型的 6 份分布式权重快照合计约占 0.89 GiB，用于逐参数复核。

遇到 OOM 时，可对整套实验统一减小批量、序列长度或模型。`D_MODEL` 必须能被 `N_HEADS` 整除，`VOCAB_SIZE` 设置词表大小。

```bash
CUDA_VISIBLE_DEVICES=0,1 N_LAYERS=6 D_MODEL=256 N_HEADS=4 SEQ_LEN=64 BATCH_SIZE=8 bash run_exp.sh
```

`GPUS` 可调大到同一节点上可见的 GPU 数。其他选项见 `bash run_exp.sh --help`。若最低预热步数为 1，仍会初始化优化器状态，正式区间的第一步可能包含 DDP 分桶重建。使用默认预热可使该初始化在测量前完成。

## 数据与图表

每次套件运行会创建独立目录 `results/runs/{cuda或cpu}-<时间>-<随机后缀>/`。同一目录下包括以下内容。

| 路径 | 内容 |
|---|---|
| `raw/<策略>-<重复编号>/run.json` | 配置、版本、设备、各 Rank 计时、显存、状态存储、哈希和逐步损失 |
| `raw/<策略>-<重复编号>/final.pt` | DDP 和 ZeRO-1 的最终 CPU 参数快照，可用于离线计算参数误差 |
| `raw/*.log` | 每次独立运行的进程输出 |
| `summary/repeats.csv`、`ranks.csv`、`losses.csv` | 重复级指标、逐 Rank 指标、跨 Rank 平均损失 |
| `summary/pairs.csv` | 配对显存节省率、损失及参数误差 |
| `summary/statistics.csv`、`summary.json` | 分组均值、样本标准差、有效观测数与验证结果 |
| `figures/*.png` | CUDA 套件的两组实验图 |
| `gpu-environment.txt` | 在 `nvidia-smi` 可用时记录驱动、GPU 清单及拓扑 |

`python plot.py` 重绘最近一次已汇总的默认路径 CUDA 套件。可传入独立套件路径重算，例如 `python plot.py results/runs/<实际套件目录>`。仅有一次重复时，样本标准差为空。显存字节数保留在原始文件与表中，图中使用 MiB。节省率按同一重复中两组各自的最大 Rank 指标计算。吞吐量按最慢 Rank 的耗时计算，汇总同时记录序列/s 和 tokens/s，Transformer 的吞吐量图使用 tokens/s，损失图使用下一 token 的平均交叉熵。

`python theoretical_analysis.py` 将理论 CSV 写入 `results/theoretical/`，生成 `figures/theoretical/` 下的四张理论图以及 `figures/diagrams/` 下的三张示意图。表中保留理论字节值，理论图使用 MiB 或 GiB。
