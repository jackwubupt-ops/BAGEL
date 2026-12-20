"""多流并行测试：allreduce（通信）与 matmul（计算）overlap。

每个版本 profile 区的开头都先下发一个超长 matmul（8192^3，~35ms on H20），让 GPU 忙起来、
CPU 有充分时间把后面的算子全部入队，消除 CPU 下发延迟对 trace 时间线的干扰。

三个版本各抓一份 chrome trace：
  1. baseline：同步 allreduce -> a+1 -> matmul，全在默认流（trace 里应完全串行）
  2. overlap v1（async）：async_op=True 发出 allreduce（kernel 落内部 NCCL 流），
     期间提交 matmul，再 wait() -> a+1
  3. overlap v2（手动 side stream）：自开一条流，把同步 allreduce 放进去
     （kernel 跟着当前流走 => 落在 side stream），默认流同时做 matmul，
     wait_stream 汇合后 a+1

运行:
  torchrun --nproc_per_node=2 test_multistream_basic.py
  TRACE_OUT_DIR=./traces torchrun --nproc_per_node=2 test_multistream_basic.py
"""
import argparse
import os
import torch
import torch.distributed as dist
from torch.profiler import profile, ProfilerActivity

BIG = 8192  # 超长 matmul 的尺寸，fp32 约 1 TFLOP，够 CPU 慢慢下发后续算子


def make_inputs(device, n=4096):
    torch.manual_seed(100)  # 两卡种子相同，保证各版本输入一致
    a = torch.full((n, n), float(int(os.environ["RANK"]) + 1), device=device)
    b = torch.randn(n, n, device=device)
    c = torch.randn(n, n, device=device)
    return a, b, c


def check(tag, h, f):
    rank = int(os.environ["RANK"])
    if torch.equal(h, f):
        print(f"[rank {rank}] PASS: {tag} 与 baseline 一致")
    else:
        raise AssertionError(f"[rank {rank}] {tag} 与 baseline 不一致")


def main():
    parser = argparse.ArgumentParser(description="NCCL AllReduce & Matmul Multi-Stream Overlap Benchmark")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.getenv("TRACE_OUT_DIR", "./traces"),
        help="Directory to export Chrome trace JSON files",
    )
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(backend="nccl")

    torch.manual_seed(200)
    big1 = torch.randn(BIG, BIG, device=device)
    big2 = torch.randn(BIG, BIG, device=device)

    def warmup(a):
        # 对每个 section 的输入形状都预热：cuBLAS 选算法、NCCL 建链
        torch.matmul(big1, big2)      # 长 matmul
        torch.matmul(a, a)            # 4096 matmul
        dist.all_reduce(torch.full_like(a, 1.0))
        torch.cuda.synchronize()

    # ---------- 1. baseline：同步 allreduce -> a+1 -> matmul，抓完整 trace ----------
    a, b, c = make_inputs(device)
    warmup(a)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        d0 = torch.matmul(big1, big2)            # 超长 matmul，GPU 忙住，CPU 尽情下发
        dist.all_reduce(a, op=dist.ReduceOp.SUM) # 排在长 matmul 之后（同流）
        f = a + 1
        d = torch.matmul(b, c)
        torch.cuda.synchronize()
    out_base = os.path.join(args.out_dir, f"trace_baseline_rank{rank}.json")
    prof.export_chrome_trace(out_base)
    print(f"[rank {rank}] baseline f[:2,:2] = {f[:2, :2].tolist()[0]}")
    print(f"[rank {rank}] baseline trace 已导出 -> {out_base}")

    # ---------- 2. overlap v1：async_op=True，NCCL kernel 走内部流 ----------
    a, b, c = make_inputs(device)
    warmup(a)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        d0 = torch.matmul(big1, big2)                        # 超长 matmul
        work = dist.all_reduce(a, op=dist.ReduceOp.SUM, async_op=True)
        d = torch.matmul(b, c)  # 不依赖 a，可与 allreduce 同时执行
        work.wait()             # 依赖 a 的计算必须等通信完成
        h = a + 1
        torch.cuda.synchronize()
    out_async = os.path.join(args.out_dir, f"trace_overlap_async_rank{rank}.json")
    prof.export_chrome_trace(out_async)
    check("overlap v1(async) h", h, f)
    print(f"[rank {rank}] overlap v1 trace 已导出 -> {out_async}")

    # ---------- 3. overlap v2：手动 side stream 放同步 allreduce ----------
    # 同步 collective 的 kernel 跟"当前流"走（torch 2.4~2.12 源码：
    # asyncOp ? ncclStreams_ : getCurrentCUDAStream），所以把它放进自开的
    # side stream，kernel 就落在 side stream 上；默认流同时做 matmul。
    a, b, c = make_inputs(device)
    warmup(a)

    s = torch.cuda.Stream()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        d0 = torch.matmul(big1, big2)                # 超长 matmul
        with torch.cuda.stream(s):
            dist.all_reduce(a, op=dist.ReduceOp.SUM) # sync 调用 => kernel 落在 s
        d = torch.matmul(b, c)                       # 默认流，与 s 上的 allreduce 并行
        torch.cuda.current_stream().wait_stream(s)   # 默认流等 s 完成
        h = a + 1
        torch.cuda.synchronize()
    out_side = os.path.join(args.out_dir, f"trace_overlap_sidestream_rank{rank}.json")
    prof.export_chrome_trace(out_side)
    check("overlap v2(side stream) h", h, f)
    print(f"[rank {rank}] overlap v2 trace 已导出 -> {out_side}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
