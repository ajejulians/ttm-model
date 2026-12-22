import os
import time
import torch
import numpy as np
from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction

MODEL_PATH = "models/pytorch"
LOG_PATH = "results/logs/gate1_pytorch.txt"
CONTEXT_LENGTH = 256
PREDICTION_LENGTH = 1
QUANTILE_LEVELS = [0.5]

def run_gate1():
    print("=== GERBANG 1: PYTORCH INFERENCE VERIFICATION ===")
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    
    device = torch.device("cpu")
    print(f"Loading model from {MODEL_PATH} on {device}...")
    model = PatchTSTFMForPrediction.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    print("Model loaded successfully.")

    # 1. Random Input Test
    x_random = torch.randn(1, CONTEXT_LENGTH, dtype=torch.float32, device=device)
    with torch.no_grad():
        out_random = model(past_values=x_random, prediction_length=PREDICTION_LENGTH, quantile_levels=QUANTILE_LEVELS)
    pred_random = out_random.quantile_outputs

    # 2. Constant Input Tests
    x_ones = torch.ones(1, CONTEXT_LENGTH, dtype=torch.float32, device=device)
    with torch.no_grad():
        out_ones = model(past_values=x_ones, prediction_length=PREDICTION_LENGTH, quantile_levels=QUANTILE_LEVELS)
    pred_ones = out_ones.quantile_outputs

    x_zeros = torch.zeros(1, CONTEXT_LENGTH, dtype=torch.float32, device=device)
    with torch.no_grad():
        out_zeros = model(past_values=x_zeros, prediction_length=PREDICTION_LENGTH, quantile_levels=QUANTILE_LEVELS)
    pred_zeros = out_zeros.quantile_outputs

    # 3. Synthetic Trend Test
    x_trend = torch.linspace(1.0, 2.0, steps=CONTEXT_LENGTH, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        out_trend = model(past_values=x_trend, prediction_length=PREDICTION_LENGTH, quantile_levels=QUANTILE_LEVELS)
    pred_trend = out_trend.quantile_outputs

    # 4. Repeated Inference (10 runs)
    print("Executing 10 repeated inferences...")
    repeat_preds = []
    repeat_latencies_ms = []
    for i in range(10):
        t0 = time.perf_counter()
        with torch.no_grad():
            rep_out = model(past_values=x_random, prediction_length=PREDICTION_LENGTH, quantile_levels=QUANTILE_LEVELS)
        t1 = time.perf_counter()
        rep_pred = rep_out.quantile_outputs
        assert torch.isfinite(rep_pred).all(), f"Run {i+1} output contains NaN/Inf"
        repeat_preds.append(rep_pred)
        repeat_latencies_ms.append((t1 - t0) * 1000)

    # Check stability across repeats
    for i in range(1, 10):
        torch.testing.assert_close(repeat_preds[0], repeat_preds[i], rtol=1e-5, atol=1e-6)

    # Aggregated verification
    all_preds = torch.cat([pred_random, pred_ones, pred_zeros, pred_trend] + repeat_preds)
    nan_count = int(torch.isnan(all_preds).sum().item())
    inf_count = int(torch.isinf(all_preds).sum().item())
    is_finite = torch.isfinite(all_preds).all().item()

    mean_out = float(pred_random.mean().item())
    min_out = float(pred_random.min().item())
    max_out = float(pred_random.max().item())

    status = "PASS" if is_finite and len(repeat_preds) == 10 and nan_count == 0 and inf_count == 0 else "FAIL"

    log_content = f"""Model ID          : ibm-granite/granite-timeseries-patchtst-fm-r1
Input shape       : {list(x_random.shape)}
Output shape      : {list(pred_random.shape)}
dtype             : {x_random.dtype}
Device            : {device}
Context length    : {CONTEXT_LENGTH}
Prediction length : {PREDICTION_LENGTH}
Quantile          : {QUANTILE_LEVELS[0]}
Mean output (rand): {mean_out:.6f}
Min output (rand) : {min_out:.6f}
Max output (rand) : {max_out:.6f}
Constant ones out : {float(pred_ones.mean().item()):.6f}
Constant zeros out: {float(pred_zeros.mean().item()):.6f}
Trend output      : {float(pred_trend.mean().item()):.6f}
10-Run Mean Latency : {np.mean(repeat_latencies_ms):.2f} ms
NaN count         : {nan_count}
Inf count         : {inf_count}
Repeated 10/10    : SUCCESS
GATE 1 STATUS     : {status}
"""
    print(log_content)
    with open(LOG_PATH, "w") as f:
        f.write(log_content)

    print(f"Gate 1 log written to {LOG_PATH}")
    assert status == "PASS", "Gate 1 validation failed!"
    print("GATE 1: PASS")

if __name__ == "__main__":
    run_gate1()
