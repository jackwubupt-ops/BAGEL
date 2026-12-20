# NCCL AllReduce 与 Matmul 多流并行（Compute-Communication Overlap）专项实验

本目录包含在 **2×NVIDIA H20（PyTorch 2.10.0+cu129, NCCL backend）** 上验证 PyTorch 集合通信与计算多流并行机制的可复现微基准脚本及实测 Chrome Trace。

详细源码级解析（基于 PyTorch `ProcessGroupNCCL.cpp`）与 Trace 截图见 [`../../docs/NCCL_allreduce_与_matmul_多流并行机制解析.pdf`](../../docs/NCCL_allreduce_与_matmul_多流并行机制解析.pdf)。

## 实验设计

`test_multistream_basic.py` 在每组对比前先提交一个超长 GEMM（$8192^3$ FP32，H20 上约 34.8 ms）占满 GPU，让 CPU 有充裕时间提前将后续所有算子入队，以减小 Host 下发延迟的影响。时间线仍可能包含跨卡等待：

1. **Baseline（同步调用，默认流）**：`dist.all_reduce(a)` → `a + 1` → `matmul(b, c)` 全落在默认流（Stream 7），严格串行。
2. **Overlap v1（`async_op=True`，PyTorch 内部 NCCL 流）**：`work = dist.all_reduce(a, async_op=True)` 落在内部 NCCL 流（Stream 18），默认流并行提交 `matmul(b, c)`，再由 `work.wait()` 建立输出依赖后执行 `a + 1`。
3. **Overlap v2（手动 `side stream` + 同步调用）**：`with torch.cuda.stream(s): dist.all_reduce(a)` 落在用户 Side Stream（Stream 22），默认流并行执行 `matmul(b, c)`，再通过 `current_stream().wait_stream(s)` 汇合。

## 实测时间线数据（Rank 0，已归档于 `./traces/`）

| 版本 | 对应 Trace 文件 | 长 GEMM (ms) | AllReduce (ms, Stream) | 小 GEMM (ms, Stream) | `a+1` (ms) | 总时长 (ms) | 通信隐藏率 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | `traces/trace_baseline_rank0.json` | 34.845 | 5.884 (`s7`) | 4.532 (`s7`) | 0.037 | **46.029** | 0% |
| Overlap v1 (`async_op`) | `traces/trace_overlap_async_rank0.json` | 34.845 | 0.256 (`s18`) | 4.545 (`s7`) | 0.035 | **39.430** | **99.86%** |
| Overlap v2 (`side stream`) | `traces/trace_overlap_sidestream_rank0.json` | 34.822 | 0.293 (`s22`) | 4.523 (`s7`) | 0.035 | **39.383** | **100%** |

## 复现方式

```bash
torchrun --nproc_per_node=2 test_multistream_basic.py --out_dir ../../trace_overlap
```

## 工程核心结论

- **优先选择 `async_op=True` + `work.wait()`**：在本次样本中与手动 side stream 的重叠比例接近（99.86% 和 100%），且自动维护输入依赖（`syncStream`）、输出依赖（`ncclEndEvent_->block(currentStream)`）与显存安全（tensor stash + `recordStream`），大幅降低跨流竞态与 Caching Allocator 显存复用踩坑风险。
- **`work.wait()` 放置原则**：在本实验配置下，主要通过当前流上的 GPU Event 建立依赖；必须把不依赖通信结果的计算放在 `all_reduce(..., async_op=True)` 与 `work.wait()` 之间，否则退化为串行；而任何读取通信结果的算子（包括 `copy_(..., non_blocking=True)`）必须在 `work.wait()` 之后。
