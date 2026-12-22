import os
import time
import numpy as np
import onnxruntime as ort

MODEL_PATH = "models/onnx/patchtst_fm_static.onnx"
LOG_PATH = "results/logs/gate3_onnxruntime.txt"
CONTEXT_LENGTH = 256

def run_gate3():
    print("=== GERBANG 3: ONNX RUNTIME INFERENCE VERIFICATION ===")
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    print(f"Creating ONNX Runtime InferenceSession for {MODEL_PATH}...")
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"])
    
    active_providers = session.get_providers()
    print("Active providers:", active_providers)

    # 1. Metadata Verification
    inputs_meta = session.get_inputs()
    outputs_meta = session.get_outputs()

    inp = inputs_meta[0]
    out = outputs_meta[0]

    print(f"Input: name='{inp.name}', shape={inp.shape}, type={inp.type}")
    print(f"Output: name='{out.name}', shape={out.shape}, type={out.type}")

    assert inp.name == "past_values", f"Expected input name 'past_values', got {inp.name}"
    assert out.name == "prediction", f"Expected output name 'prediction', got {out.name}"

    # 2. Input test sets
    x_random = np.random.randn(1, CONTEXT_LENGTH).astype(np.float32)
    x_ones = np.ones((1, CONTEXT_LENGTH), dtype=np.float32)
    x_zeros = np.zeros((1, CONTEXT_LENGTH), dtype=np.float32)
    x_trend = np.linspace(1.0, 2.0, num=CONTEXT_LENGTH, dtype=np.float32).reshape(1, CONTEXT_LENGTH)

    pred_random = session.run(None, {"past_values": x_random})[0]
    pred_ones = session.run(None, {"past_values": x_ones})[0]
    pred_zeros = session.run(None, {"past_values": x_zeros})[0]
    pred_trend = session.run(None, {"past_values": x_trend})[0]

    print(f"Random output shape: {pred_random.shape}, val: {pred_random.flatten()[0]:.6f}")
    print(f"Ones output shape  : {pred_ones.shape}, val: {pred_ones.flatten()[0]:.6f}")
    print(f"Zeros output shape : {pred_zeros.shape}, val: {pred_zeros.flatten()[0]:.6f}")
    print(f"Trend output shape : {pred_trend.shape}, val: {pred_trend.flatten()[0]:.6f}")

    # 3. Repeated Inference (10 runs)
    print("Executing 10 repeated ORT inferences...")
    repeat_preds = []
    repeat_latencies_ms = []
    for i in range(10):
        t0 = time.perf_counter()
        pred = session.run(None, {"past_values": x_random})[0]
        t1 = time.perf_counter()
        assert np.isfinite(pred).all(), f"Run {i+1} output contains NaN/Inf"
        repeat_preds.append(pred)
        repeat_latencies_ms.append((t1 - t0) * 1000)

    # Check stability across repeats
    for i in range(1, 10):
        np.testing.assert_allclose(repeat_preds[0], repeat_preds[i], rtol=1e-6, atol=1e-7)

    all_preds = np.concatenate([pred_random, pred_ones, pred_zeros, pred_trend] + repeat_preds)
    nan_count = int(np.isnan(all_preds).sum())
    inf_count = int(np.isinf(all_preds).sum())
    is_finite = bool(np.isfinite(all_preds).all())

    status = "PASS" if is_finite and len(repeat_preds) == 10 and nan_count == 0 and inf_count == 0 else "FAIL"

    log_content = f"""ONNX Model Path     : {MODEL_PATH}
Execution Provider  : {active_providers}
Input Name          : {inp.name}
Input Shape         : {inp.shape}
Input Type          : {inp.type}
Output Name         : {out.name}
Output Shape        : {out.shape}
Output Type         : {out.type}
Context Length      : {CONTEXT_LENGTH}
Prediction Length   : 1
Quantile            : 0.5
Mean output (rand)  : {float(np.mean(pred_random)):.6f}
Constant ones out   : {float(np.mean(pred_ones)):.6f}
Constant zeros out  : {float(np.mean(pred_zeros)):.6f}
Trend output        : {float(np.mean(pred_trend)):.6f}
10-Run Mean Latency : {np.mean(repeat_latencies_ms):.2f} ms
NaN count           : {nan_count}
Inf count           : {inf_count}
Repeated 10/10      : SUCCESS
GATE 3 STATUS       : {status}
"""
    print(log_content)
    with open(LOG_PATH, "w") as f:
        f.write(log_content)

    print(f"Gate 3 log written to {LOG_PATH}")
    assert status == "PASS", "Gate 3 validation failed!"
    print("GATE 3: PASS")

if __name__ == "__main__":
    run_gate3()
