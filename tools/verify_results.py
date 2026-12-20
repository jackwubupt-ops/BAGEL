"""Offline checks for archived rank-0 results. No model weights or GPU required."""
import json
from pathlib import Path

from analyze_h20_trace import analyze_trace

ROOT = Path(__file__).resolve().parents[1]


def verify():
    results = json.loads((ROOT / "docs/h20_trace_summary.json").read_text(encoding="utf-8"))
    base, opt = results["baseline"], results["optimized"]
    for row in (base, opt):
        assert row["gpu"] == "NVIDIA H20" and row["world_size"] == 8
        assert abs(row["gpu_busy_ms"] + row["gpu_idle_ms"] - row["span_ms"]) < 0.02
        sync = row["cuda_runtime_sync"]["cudaStreamSynchronize"]
        callers = row["stream_sync_callers"].values()
        assert sum(x["count"] for x in callers) == sync["count"]
        assert abs(sum(x["ms"] for x in callers) - sync["ms"]) < 0.03
    before, after = [r["cuda_runtime_sync"]["cudaStreamSynchronize"] for r in (base, opt)]
    assert (before["count"], after["count"]) == (130, 46)
    assert round(100 * (1 - after["ms"] / before["ms"]), 1) == 66.8
    assert round(100 * (1 - opt["gpu_idle_ms"] / base["gpu_idle_ms"]), 1) == 16.5
    assert round(100 * (opt["span_ms"] / base["span_ms"] - 1), 2) == 0.65
    print("8 GPUs | archived summary: stream sync -66.8%, idle -16.5%, span +0.65%")
    traces = ROOT / "experiments/nccl_multistream_overlap/traces"
    for name, span, hidden in (("baseline", 46.03, 0), ("overlap_async", 39.43, 99.86),
                               ("overlap_sidestream", 39.38, 100)):
        r = analyze_trace(str(traces / f"trace_{name}_rank0.json"))
        assert (r["span_ms"], r["comm_hidden_pct"]) == (span, hidden), r
        print(f"2 GPUs | {name}: {span} ms, NCCL overlap {hidden}%")


if __name__ == "__main__":
    verify()
