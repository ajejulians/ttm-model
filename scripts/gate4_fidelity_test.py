import os
import glob
import numpy as np
import pandas as pd
import torch
import onnxruntime as ort
from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction

PYTORCH_MODEL_PATH = "models/pytorch"
ONNX_MODEL_PATH = "models/onnx/patchtst_fm_static.onnx"
PROCESSED_DATA_DIR = "data/processed"
RESULTS_CSV_PATH = "results/fidelity/fidelity_results.csv"
CONTEXT_LENGTH = 256
PREDICTION_LENGTH = 1
QUANTILE_LEVELS = [0.5]
RTOL = 1e-4
ATOL = 1e-5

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

def generate_test_dataset():
    samples = []
    np.random.seed(42)

    # 1. Random Input (20 samples)
    for i in range(20):
        x = np.random.randn(1, CONTEXT_LENGTH).astype(np.float32)
        samples.append({
            "ticker": "RANDOM",
            "input_type": "random_gaussian",
            "data": x
        })

    # 2. Constant Input (10 samples)
    constant_values = [0.0, 1.0, -1.0, 0.5, 2.0, 5.0, 10.0, 50.0, 100.0, 1000.0]
    for c in constant_values:
        x = np.full((1, CONTEXT_LENGTH), fill_value=c, dtype=np.float32)
        samples.append({
            "ticker": "CONSTANT",
            "input_type": f"constant_{c}",
            "data": x
        })

    # 3. Synthetic Trend & Periodic (10 samples)
    # Upward linear
    samples.append({"ticker": "TREND", "input_type": "trend_up_linear", "data": np.linspace(1.0, 10.0, CONTEXT_LENGTH, dtype=np.float32).reshape(1, CONTEXT_LENGTH)})
    # Downward linear
    samples.append({"ticker": "TREND", "input_type": "trend_down_linear", "data": np.linspace(10.0, 1.0, CONTEXT_LENGTH, dtype=np.float32).reshape(1, CONTEXT_LENGTH)})
    # Sinusoidal waves with different frequencies
    for freq in [1.0, 2.0, 5.0, 10.0]:
        t = np.linspace(0, freq * 2 * np.pi, CONTEXT_LENGTH, dtype=np.float32)
        samples.append({"ticker": "TREND", "input_type": f"sine_wave_f{freq}", "data": np.sin(t).reshape(1, CONTEXT_LENGTH)})
    # Exponential growth & decay
    samples.append({"ticker": "TREND", "input_type": "exp_growth", "data": np.exp(np.linspace(0, 2, CONTEXT_LENGTH, dtype=np.float32)).reshape(1, CONTEXT_LENGTH)})
    samples.append({"ticker": "TREND", "input_type": "exp_decay", "data": np.exp(np.linspace(2, 0, CONTEXT_LENGTH, dtype=np.float32)).reshape(1, CONTEXT_LENGTH)})
    # Step functions
    step1 = np.ones((1, CONTEXT_LENGTH), dtype=np.float32)
    step1[:, CONTEXT_LENGTH//2:] = 5.0
    samples.append({"ticker": "TREND", "input_type": "step_function_up", "data": step1})
    step2 = np.full((1, CONTEXT_LENGTH), 5.0, dtype=np.float32)
    step2[:, CONTEXT_LENGTH//2:] = 1.0
    samples.append({"ticker": "TREND", "input_type": "step_function_down", "data": step2})

    # 4. Real Stock Sequences (80 samples: 4 tickers x 20 windows)
    stock_files = glob.glob(os.path.join(PROCESSED_DATA_DIR, "*_windows.npy"))
    for sf in stock_files:
        ticker_name = os.path.basename(sf).replace("_windows.npy", "")
        windows = np.load(sf)
        for w_idx in range(len(windows)):
            x = windows[w_idx:w_idx+1].astype(np.float32)
            samples.append({
                "ticker": ticker_name,
                "input_type": f"real_window_{w_idx+1}",
                "data": x
            })

    return samples

def run_gate4():
    print("=== GERBANG 4: NUMERICAL FIDELITY TEST ===")
    os.makedirs(os.path.dirname(RESULTS_CSV_PATH), exist_ok=True)

    print("Loading PyTorch model...")
    pt_model = PatchTSTFMForPrediction.from_pretrained(PYTORCH_MODEL_PATH)
    pt_model.eval()
    wrapper = PatchTSTExportWrapper(pt_model)
    wrapper.eval()

    print(f"Creating ONNX Runtime session for {ONNX_MODEL_PATH}...")
    sess_options = ort.SessionOptions()
    session = ort.InferenceSession(ONNX_MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"])

    dataset = generate_test_dataset()
    print(f"Total test sequences prepared: {len(dataset)}")

    records = []
    allclose_flags = []
    abs_diffs = []
    rel_diffs = []

    for idx, item in enumerate(dataset):
        x_np = item["data"]
        x_torch = torch.from_numpy(x_np)

        with torch.no_grad():
            torch_out = wrapper(x_torch).cpu().numpy()

        onnx_out = session.run(None, {"past_values": x_np})[0]

        torch_scalar = float(torch_out.flatten()[0])
        onnx_scalar = float(onnx_out.flatten()[0])

        abs_diff = float(np.abs(torch_scalar - onnx_scalar))
        rel_diff = float(abs_diff / (abs(torch_scalar) + 1e-7))
        is_close = bool(np.allclose(torch_out, onnx_out, rtol=RTOL, atol=ATOL))

        records.append({
            "sample_id": idx + 1,
            "ticker": item["ticker"],
            "input_type": item["input_type"],
            "torch_output": torch_scalar,
            "onnx_output": onnx_scalar,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
            "allclose": is_close
        })

        allclose_flags.append(is_close)
        abs_diffs.append(abs_diff)
        rel_diffs.append(rel_diff)

    df_results = pd.DataFrame(records)
    df_results.to_csv(RESULTS_CSV_PATH, index=False)
    print(f"Fidelity results saved to {RESULTS_CSV_PATH}")

    # Summary Statistics
    total_samples = len(records)
    pass_count = sum(allclose_flags)
    pass_pct = (pass_count / total_samples) * 100
    mean_abs_diff = float(np.mean(abs_diffs))
    max_abs_diff = float(np.max(abs_diffs))
    mean_rel_diff = float(np.mean(rel_diffs))
    max_rel_diff = float(np.max(rel_diffs))

    print("\n--- FIDELITY TEST SUMMARY ---")
    print(f"Total Samples Tested     : {total_samples}")
    print(f"Samples Passing Allclose : {pass_count} / {total_samples} ({pass_pct:.2f}%)")
    print(f"Tolerance                : rtol={RTOL}, atol={ATOL}")
    print(f"Mean Absolute Difference : {mean_abs_diff:.8e}")
    print(f"Max Absolute Difference  : {max_abs_diff:.8e}")
    print(f"Mean Relative Difference : {mean_rel_diff:.8e}")
    print(f"Max Relative Difference  : {max_rel_diff:.8e}")

    # Group summary by ticker / category
    print("\n--- FIDELITY BY GROUP ---")
    summary_by_ticker = df_results.groupby("ticker").agg(
        count=("sample_id", "count"),
        mean_abs_diff=("abs_diff", "mean"),
        max_abs_diff=("abs_diff", "max"),
        allclose_pass_rate=("allclose", "mean")
    )
    print(summary_by_ticker.to_string())

    status = "PASS" if pass_pct == 100.0 else "FAIL"
    print(f"\nGATE 4 STATUS: {status}")
    assert status == "PASS", f"Gate 4 failed: pass percentage {pass_pct}% < 100%"
    print("GATE 4: PASS")

if __name__ == "__main__":
    run_gate4()
