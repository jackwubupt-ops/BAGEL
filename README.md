# BAGEL-7B-MoT 多模态训练性能优化

[项目产出报告 PDF](docs/BAGEL-H20-report.pdf) · [技术分析](docs/GPU_Performance_Optimization_Report.md) · [8 卡统计摘要](docs/h20_trace_summary.json) · [双卡实验与原始 Trace](experiments/nccl_multistream_overlap/) · [上游 BAGEL](https://github.com/ByteDance-Seed/Bagel)

**减少 CPU 等待后，训练会同比例加速吗？** 在 8 张 H20 的 FSDP 训练中，3 个采样步内的 `cudaStreamSynchronize` 累计耗时减少了 **798.24 ms**，GPU 空闲时间减少了 **23.38 ms**。但同一窗口内，未被计算覆盖的 NCCL 时间增加了 **266.70 ms**，GPU 时间跨度增长 **0.65%**。这次实验验证了局部同步优化，尚未观察到训练整体加速。

## 训练 Trace 里，时间花在哪里

对照来自 8×NVIDIA H20、NCCL 2.21.5、Rank 0 的 ProfilerStep #3–#5。两组只切换异步优化，均关闭融合算子。时间单位为 ms。

| 观测项 | 基线 | 异步优化 | 变化 |
|:--|--:|--:|--:|
| 主机端流同步累计耗时 | 1,195.46 | 397.22 | **−66.8%** |
| 流同步调用次数 | 130 | 46 | −84 次 |
| 其中由 `aten::nonzero` 触发的同步 | 477.65 | 0.00 | −3 次 |
| 其中由 `aten::copy_` 触发的同步 | 320.67 | 0.09 | −99.97% |
| GPU 空闲时间 | 141.95 | 118.57 | **−16.5%** |
| NCCL 与计算的重叠比例 | 88.57% | 85.42% | −3.15 个百分点 |
| 未被计算覆盖的 NCCL 时间 | 1,025.50 | 1,292.20 | +266.70 |
| 首个至末个 GPU 事件的跨度 | 17,488.77 | 17,602.64 | **+0.65%** |

[分析脚本](tools/analyze_h20_trace.py)合并 GPU 事件区间，按 NCCL 与计算区间的交集时长除以 NCCL 活跃时长计算重叠比例。主机同步可与 GPU 工作同时发生，二者的耗时不能直接相加。时间线上有活动的比例也不能代替 SM 利用率或 MFU。只有一个短窗口，无法推断稳态吞吐。

### 对应改动

- [批次搬运](data/dataset_base.py)和[时间步编码](modeling/bagel/modeling_utils.py)使用锁页内存、非阻塞 H2D 和设备端张量构造，减少主机等待。
- [生成损失](modeling/bagel/flow_loss.py)在全部 VAE token 都有监督时省去动态布尔索引。图像编辑批次可能含有干净的条件图，预测与目标数量不同时仍按时间步筛选。这个保护是发布前补充的，表中数据来自原始实验。
- [训练循环](train/pretrain_unified_navit.py)在前向前发起统计量 AllReduce，在读取结果前调用 `work.wait()`，再通过 CUDA Event 等待异步回传。日志窗口累积所有微步。
- 可选的 [SigLIP LayerNorm](modeling/bagel/siglip_navit.py)、[Qwen2 RMSNorm 与 RoPE](modeling/qwen2/modeling_qwen2.py) 和 AdamW 融合路径依赖 Apex、TransformerEngine 的具体版本。该路径为实验实现，未在本次对照中验证接口、数值等价性或加速幅度，默认关闭。

## 独立实验 · AllReduce 与矩阵乘法能重叠多少

[实验代码](experiments/nccl_multistream_overlap/test_multistream_basic.py)在 2×H20 上比较三种调度方式。下表由归档的 Rank 0 Trace 计算，每种方式各一次，包含开头的长矩阵乘法。

| 调度方式 | GPU 时间跨度 | NCCL 与计算重叠比例 |
|:--|--:|--:|
| 同步串行 | 46.03 ms | 0% |
| 异步 AllReduce，独立矩阵乘法后再等待 | 39.43 ms | **99.86%** |
| 手动建立独立流 | 39.38 ms | 100% |

异步方案的窗口缩短 **14.3%**。PDF 将 99.86% 取整为 100%。基线 AllReduce 本身耗时也更长，可能包含跨卡等待，不能将全部差异归因于重叠，更不能外推到 8 卡训练。[多流机制解析 PDF](docs/NCCL_allreduce_与_matmul_多流并行机制解析.pdf)

## 如何核验

在仓库根目录运行。第一条命令仅用 Python 标准库，检查 8 卡摘要的一致性并重新分析三份双卡 Trace。第二条需要 PyTorch，在 CPU 和可用的 CUDA 设备上核对四种批次的损失及梯度。

```bash
python tools/verify_results.py
python tools/check_flow_loss.py
```

两个训练 Trace 合计约 1.06 GB，仓库仅保留[摘要](docs/h20_trace_summary.json)。如已有原始文件，或自行采集了相同 Rank 的两组 Trace，可运行以下命令重新统计。

```bash
python tools/analyze_h20_trace.py --baseline /path/to/h20.json \
  --optimized /path/to/h20_opt.json --export-json comparison.json
```

## 重新采集

### 8 卡训练

准备 Linux、CUDA、Python 3.10、[BAGEL 权重](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT)和[示例数据](TRAIN.md)。按本机环境安装匹配的 PyTorch 与 FlashAttention。下列命令沿用项目依赖版本。

```bash
pip install -r requirements.txt
pip install flash_attn==2.5.8 --no-build-isolation

export BAGEL_DATA_ROOT=/data/bagel_example
export MODEL_PATH=/data/BAGEL-7B-MoT
export ENABLE_PROFILER=1 FUSEDOP_OPTIM=0
ASYNC_OP_OPTIM=0 TRACE_DIR=./trace_base bash scripts/train_h20_opt.sh
ASYNC_OP_OPTIM=1 TRACE_DIR=./trace_opt bash scripts/train_h20_opt.sh
```

[启动脚本](scripts/train_h20_opt.sh)在采集模式默认跑 6 步，包括跳过、等待和预热各 1 步，随后记录 3 步。默认关闭自动续训，W&B 使用离线模式。两组日志和检查点目录按优化开关分开。训练结束会写出检查点，请预留磁盘空间。指定 `TOTAL_STEPS` 可改变总步数。

### 双卡微基准

原实验环境为 PyTorch 2.10.0+cu129，与训练环境分开。在两张支持 NCCL 的 GPU 上运行，输出到新目录，保留仓库中的原始样本。

```bash
torchrun --nproc_per_node=2 experiments/nccl_multistream_overlap/test_multistream_basic.py \
  --out_dir ./trace_overlap
```

## 来源与许可

基于 [ByteDance-Seed/BAGEL](https://github.com/ByteDance-Seed/Bagel) 二次开发，保留 [Apache-2.0 许可](LICENSE)、[上游说明](docs/UPSTREAM_BAGEL_README.md)与[评测指南](EVAL.md)。本仓库的改动集中在训练、数据搬运、算子开关、Trace 分析与多流实验。
