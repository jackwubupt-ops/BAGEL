#!/usr/bin/env python3
"""PyTorch Chrome Trace Analyzer for BAGEL GPU Performance Optimization.

Parses PyTorch Profiler JSON traces (e.g., 8xH20 baseline vs optimized) and reports:
  1. GPU hardware & distributed topology metadata
  2. GPU active time, idle bubbles, compute/comm overlap rate, and exposed comm stall
  3. Kernel time breakdown by functional group (GEMM, FMHA, NCCL, Elementwise, Indexing, etc.)
  4. CUDA runtime synchronization attribution to the innermost enclosing CPU operator
  5. Host-to-Device / Device-to-Host Memcpy breakdown (Pinned vs Pageable)

Usage:
  python tools/analyze_h20_trace.py --baseline path/to/h20.json --optimized path/to/h20_opt.json
  python tools/analyze_h20_trace.py --baseline path/to/h20.json --export-json summary.json
"""
import argparse
import bisect
import collections
import json
from typing import Any, Dict, List, Tuple


def _merge_intervals(ivs: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not ivs:
        return []
    ivs = sorted(ivs)
    merged = [ivs[0]]
    for s, e in ivs[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _total_ms(ivs: List[Tuple[float, float]]) -> float:
    return sum(e - s for s, e in ivs) / 1000.0


def _intersect_ms(a: List[Tuple[float, float]], b: List[Tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total / 1000.0


def _classify_kernel(name: str, cat: str) -> str:
    nl = name.lower()
    if cat == "gpu_memcpy":
        if "htod" in nl:
            return "Memcpy HtoD"
        if "dtoh" in nl:
            return "Memcpy DtoH"
        if "dtod" in nl:
            return "Memcpy DtoD"
        return "Memcpy Other"
    if cat == "gpu_memset":
        return "Memset"
    if "nccl" in nl:
        if "reducescatter" in nl:
            return "NCCL ReduceScatter"
        if "allgather" in nl:
            return "NCCL AllGather"
        if "allreduce" in nl:
            return "NCCL AllReduce"
        return "NCCL Other"
    if "gemm" in nl or ("cutlass" in nl and "fmha" not in nl and "attention" not in nl):
        return "GEMM / Linear"
    if "fmha" in nl or "flash" in nl or "attention" in nl:
        return "FlashAttention / FMHA"
    if "rms" in nl or "layer_norm" in nl or "layernorm" in nl:
        return "Norm (LayerNorm/RMSNorm)"
    if "rope" in nl or "rotary" in nl:
        return "RoPE"
    if "adam" in nl or "multi_tensor" in nl:
        return "Optimizer (AdamW/MultiTensor)"
    if "index" in nl or "gather" in nl or "scatter" in nl or "cat" in nl:
        return "Indexing / Gather / Scatter"
    if "elementwise" in nl or "reduce_kernel" in nl or "softmax" in nl:
        return "Elementwise / Reduction"
    return "Other Compute"


def analyze_trace(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    dev = (data.get("deviceProperties") or [{}])[0] if isinstance(data, dict) else {}
    dist_info = data.get("distributedInfo", {}) if isinstance(data, dict) else {}

    kernels = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("dur", 0) > 0]
    group_dur = collections.defaultdict(float)
    group_cnt = collections.Counter()
    comm_ivs, comp_ivs, mem_ivs = [], [], []

    for k in kernels:
        g = _classify_kernel(k.get("name", ""), k.get("cat", ""))
        group_dur[g] += k["dur"] / 1000.0
        group_cnt[g] += 1
        iv = (k["ts"], k["ts"] + k["dur"])
        if g.startswith("NCCL"):
            comm_ivs.append(iv)
        elif g.startswith("Memcpy") or g == "Memset":
            mem_ivs.append(iv)
        else:
            comp_ivs.append(iv)

    m_comp = _merge_intervals(comp_ivs)
    m_comm = _merge_intervals(comm_ivs)
    m_all = _merge_intervals(comp_ivs + comm_ivs + mem_ivs)
    span_ms = (m_all[-1][1] - m_all[0][0]) / 1000.0 if m_all else 0.0
    busy_ms = _total_ms(m_all)
    comp_ms = _total_ms(m_comp)
    comm_ms = _total_ms(m_comm)
    overlap_ms = _intersect_ms(m_comp, m_comm)
    idle_ms = max(span_ms - busy_ms, 0.0)
    big_gaps = [
        (m_all[i][0] - m_all[i - 1][1]) / 1000.0
        for i in range(1, len(m_all))
        if (m_all[i][0] - m_all[i - 1][1]) > 500
    ]

    # CUDA runtime summary
    rt_stats = collections.defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.get("cat") == "cuda_runtime":
            name = e.get("name", "")
            rt_stats[name][0] += 1
            rt_stats[name][1] += e.get("dur", 0) / 1000.0

    # Attribute cudaStreamSynchronize to innermost cpu_op
    ss_events = [e for e in events if e.get("cat") == "cuda_runtime" and e.get("name") == "cudaStreamSynchronize"]
    cpu_ops = sorted(
        (e["ts"], e["ts"] + e.get("dur", 0), e.get("name", ""))
        for e in events
        if e.get("cat") == "cpu_op" and e.get("dur", 0) > 0
    )
    cpu_starts = [x[0] for x in cpu_ops]
    ss_callers = collections.defaultdict(lambda: [0, 0.0])
    for ss in ss_events:
        t = ss["ts"]
        end = t + ss.get("dur", 0)
        idx = bisect.bisect_right(cpu_starts, t)
        best = None
        for j in range(max(0, idx - 30), idx):
            s, en, nm = cpu_ops[j]
            if s <= t and en >= end:
                if best is None or (en - s) < (best[1] - best[0]):
                    best = (s, en, nm)
        key = best[2] if best else "<no cpu_op>"
        ss_callers[key][0] += 1
        ss_callers[key][1] += ss.get("dur", 0) / 1000.0

    # Memcpy breakdown
    memcpy_stats = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for e in events:
        if e.get("cat") == "gpu_memcpy":
            n = e.get("name", "")
            memcpy_stats[n][0] += 1
            memcpy_stats[n][1] += e.get("dur", 0) / 1000.0
            memcpy_stats[n][2] += e.get("args", {}).get("bytes", 0) / (1024 ** 2)

    return {
        "file": path,
        "gpu": dev.get("name", "Unknown"),
        "world_size": dist_info.get("world_size", 1),
        "nccl_version": dist_info.get("nccl_version", "Unknown"),
        "span_ms": round(span_ms, 2),
        "gpu_busy_ms": round(busy_ms, 2),
        "gpu_util_pct": round(busy_ms / span_ms * 100, 2) if span_ms else 0.0,
        "gpu_idle_ms": round(idle_ms, 2),
        "big_gaps_gt_0_5ms": {"count": len(big_gaps), "total_ms": round(sum(big_gaps), 2)},
        "compute_active_ms": round(comp_ms, 2),
        "comm_active_ms": round(comm_ms, 2),
        "comm_comp_overlap_ms": round(overlap_ms, 2),
        "comm_hidden_pct": round(overlap_ms / comm_ms * 100, 2) if comm_ms else 0.0,
        "comm_exposed_ms": round(comm_ms - overlap_ms, 2),
        "kernel_groups_ms": {k: {"ms": round(v, 2), "count": group_cnt[k]} for k, v in sorted(group_dur.items(), key=lambda x: -x[1])},
        "cuda_runtime_sync": {
            k: {"count": v[0], "ms": round(v[1], 2)}
            for k, v in sorted(rt_stats.items(), key=lambda x: -x[1][1])
            if any(tok in k for tok in ("Sync", "Memcpy", "Memset", "Launch"))
        },
        "stream_sync_callers": {
            k: {"count": v[0], "ms": round(v[1], 2)}
            for k, v in sorted(ss_callers.items(), key=lambda x: -x[1][1])
        },
        "memcpy_breakdown": {
            k: {"count": v[0], "ms": round(v[1], 2), "mb": round(v[2], 2)}
            for k, v in sorted(memcpy_stats.items(), key=lambda x: -x[1][0])
        },
    }


def print_report(res: Dict[str, Any], title: str) -> None:
    print(f"\n==================== {title} ====================")
    print(f"GPU: {res['gpu']} | World Size: {res['world_size']} | NCCL: {res['nccl_version']}")
    print(f"Total Span: {res['span_ms']:.2f} ms | GPU Busy: {res['gpu_busy_ms']:.2f} ms ({res['gpu_util_pct']:.2f}%) | Idle: {res['gpu_idle_ms']:.2f} ms")
    print(f"GPU Bubbles (>0.5ms): {res['big_gaps_gt_0_5ms']['count']} gaps, {res['big_gaps_gt_0_5ms']['total_ms']:.2f} ms")
    print(f"Compute: {res['compute_active_ms']:.2f} ms | NCCL: {res['comm_active_ms']:.2f} ms | Overlap: {res['comm_comp_overlap_ms']:.2f} ms ({res['comm_hidden_pct']:.2f}%) | Exposed Comm: {res['comm_exposed_ms']:.2f} ms")
    ss = res["cuda_runtime_sync"].get("cudaStreamSynchronize", {"count": 0, "ms": 0.0})
    print(f"cudaStreamSynchronize: {ss['count']} calls, {ss['ms']:.2f} ms")
    for caller, stat in res["stream_sync_callers"].items():
        print(f"  - {caller:34s}: cnt={stat['count']:4d}, dur={stat['ms']:8.2f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PyTorch Chrome Traces for BAGEL GPU Optimization")
    parser.add_argument("--baseline", type=str, required=True, help="Path to baseline trace JSON (e.g., h20.json)")
    parser.add_argument("--optimized", type=str, default=None, help="Path to optimized trace JSON (e.g., h20_opt.json)")
    parser.add_argument("--export-json", type=str, default=None, help="Optional path to export structured summary JSON")
    args = parser.parse_args()

    out = {"baseline": analyze_trace(args.baseline)}
    print_report(out["baseline"], "BASELINE")

    if args.optimized:
        out["optimized"] = analyze_trace(args.optimized)
        print_report(out["optimized"], "OPTIMIZED")
        b_ss = out["baseline"]["cuda_runtime_sync"].get("cudaStreamSynchronize", {"count": 0, "ms": 0.0})
        o_ss = out["optimized"]["cuda_runtime_sync"].get("cudaStreamSynchronize", {"count": 0, "ms": 0.0})
        if b_ss["ms"] > 0:
            print("\n==================== DELTA SUMMARY ====================")
            print(f"cudaStreamSynchronize calls: {b_ss['count']} -> {o_ss['count']} ({(o_ss['count']-b_ss['count'])/b_ss['count']*100:+.1f}%)")
            print(f"cudaStreamSynchronize time : {b_ss['ms']:.2f} ms -> {o_ss['ms']:.2f} ms ({(o_ss['ms']-b_ss['ms'])/b_ss['ms']*100:+.1f}%)")
            b_idle, o_idle = out["baseline"]["gpu_idle_ms"], out["optimized"]["gpu_idle_ms"]
            delta = f"{(o_idle-b_idle)/b_idle*100:+.1f}%" if b_idle else "n/a"
            print(f"GPU Idle / Bubbles         : {b_idle:.2f} ms -> {o_idle:.2f} ms ({delta})")

    if args.export_json:
        with open(args.export_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\nExported summary JSON to {args.export_json}")


if __name__ == "__main__":
    main()
