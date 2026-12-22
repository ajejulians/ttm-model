import os
import time
import psutil
import numpy as np
import pandas as pd
import torch
import onnxruntime as ort
from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction

PYTORCH_MODEL_PATH = "models/pytorch"
ONNX_MODEL_PATH = "models/onnx/patchtst_fm_static.onnx"
OUTPUT_CSV = "results/benchmark/smoke_benchmark.csv"
CONTEXT_LENGTH = 256
PREDICTION_LENGTH = 1
QUANTILE_LEVELS = [0.5]
WARMUP_RUNS = 20
BENCHMARK_RUNS = 100

class PatchTSTExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, past_values):
        outputs = self.model(
            past_values=past_values,
            prediction_length=PREDICTION_LENGTH,
            quantile_levels=QUANTILE_LEVELS,
        )
        return outputs.quantile_outputs

def run_benchmark():
    print("=== EXECUTING SMOKE BENCHMARK (PyTorch vs ONNX Runtime) ===")
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    process = psutil.Process(os.getpid())

    # --- 1. PyTorch Benchmark ---
    print("\n[1/2] Benchmarking PyTorch Native Inference...")
    pt_model = PatchTSTFMForPrediction.from_pretrained(PYTORCH_MODEL_PATH)
    pt_model.eval()
    pt_wrapper = PatchTSTExportWrapper(pt_model)
    pt_wrapper.eval()

    dummy_torch = torch.randn(1, CONTEXT_LENGTH, dtype=torch.float32)

    # Warmup
    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = pt_wrapper(dummy_torch)

    pt_times_ms = []
    pt_mem_before = process.memory_info().rss / (1024 * 1024)

    for i in range(BENCHMARK_RUNS):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = pt_wrapper(dummy_torch)
        t1 = time.perf_counter()
        pt_times_ms.append((t1 - t0) * 1000)

    pt_mem_after = process.memory_info().rss / (1024 * 1024)
    pt_arr = np.array(pt_times_ms)

    # Free PyTorch memory before ORT
    del pt_wrapper
    del pt_model
    import gc
    gc.collect()

    # --- 2. ONNX Runtime Benchmark ---
    print("\n[2/2] Benchmarking ONNX Runtime Inference...")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(ONNX_MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"])

    dummy_ort = np.random.randn(1, CONTEXT_LENGTH).astype(np.float32)

    # Warmup
    for _ in range(WARMUP_RUNS):
        _ = session.run(None, {"past_values": dummy_ort})

    ort_times_ms = []
    ort_mem_before = process.memory_info().rss / (1024 * 1024)

    for i in range(BENCHMARK_RUNS):
        t0 = time.perf_counter()
        _ = session.run(None, {"past_values": dummy_ort})
        t1 = time.perf_counter()
        ort_times_ms.append((t1 - t0) * 1000)

    ort_mem_after = process.memory_info().rss / (1024 * 1024)
    ort_arr = np.array(ort_times_ms)

    # --- 3. Compute Summary ---
    pt_summary = {
        "runtime": "PyTorch Native",
        "iterations": BENCHMARK_RUNS,
        "warmup": WARMUP_RUNS,
        "mean_ms": np.mean(pt_arr),
        "std_ms": np.std(pt_arr),
        "p50_ms": np.percentile(pt_arr, 50),
        "p95_ms": np.percentile(pt_arr, 95),
        "p99_ms": np.percentile(pt_arr, 99),
        "min_ms": np.min(pt_arr),
        "max_ms": np.max(pt_arr),
        "throughput_fps": 1000.0 / np.mean(pt_arr),
        "ram_rss_mb": pt_mem_after
    }

    ort_summary = {
        "runtime": "ONNX Runtime (CPU)",
        "iterations": BENCHMARK_RUNS,
        "warmup": WARMUP_RUNS,
        "mean_ms": np.mean(ort_arr),
        "std_ms": np.std(ort_arr),
        "p50_ms": np.percentile(ort_arr, 50),
        "p95_ms": np.percentile(ort_arr, 95),
        "p99_ms": np.percentile(ort_arr, 99),
        "min_ms": np.min(ort_arr),
        "max_ms": np.max(ort_arr),
        "throughput_fps": 1000.0 / np.mean(ort_arr),
        "ram_rss_mb": ort_mem_after
    }

    df_bench = pd.DataFrame([pt_summary, ort_summary])
    df_bench.to_csv(OUTPUT_CSV, index=False)
    print(f"\nBenchmark results saved to {OUTPUT_CSV}")

    speedup = pt_summary["mean_ms"] / ort_summary["mean_ms"]

    print("\n================ BENCHMARK COMPARISON ================")
    print(df_bench.to_string(index=False))
    print(f"\nSpeedup: ONNX Runtime is {speedup:.2f}x faster than PyTorch Native on CPU.")
    print("======================================================")

if __name__ == "__main__":
    run_benchmark()
