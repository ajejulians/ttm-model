# Technical Feasibility Decision

## Model
ibm-granite/granite-timeseries-patchtst-fm-r1

## Environment
- CPU: AMD64 Family 25 Model 80 Stepping 0 (6 physical, 12 logical cores)
- RAM: 15.41 GB Total
- Python: 3.12.0
- PyTorch: 2.14.0+cpu
- ONNX: 1.23.0
- ONNX Runtime: 1.30.0

## Gate Results

| Gate | Result |
|---|---|
| PyTorch Inference | PASS |
| ONNX Export | PASS |
| ONNX Runtime | PASS |
| Numerical Fidelity | PASS |

## Fidelity Result
- Mean Absolute Difference: 1.91286455e-04
- Maximum Absolute Difference: 9.76562500e-04
- Mean Relative Difference: 1.17651119e-07
- Percentage allclose: 100.00% (120 / 120 samples across Random, Constant, Trend, and Real Stock Sequences BBCA, BBRI, BMRI, BBNI)

## Resource Observation
- PyTorch Native Mean Latency: 219.28 ms
- ONNX Runtime Mean Latency: 82.94 ms (2.64x speedup)
- PyTorch RAM (RSS): 1478.90 MB
- ONNX Runtime RAM (RSS): 872.73 MB (40.99% memory reduction)
- ONNX file size: 368.79 MB (386,703,558 bytes)

## Decision
GO

## Limitation
- Model diekspor dan divalidasi pada konfigurasi static sequence length (context_length = 256, prediction_length = 1, quantile = 0.5, batch_size = 1).
- Eksekusi divalidasi stabil pada CPU Execution Provider (`CPUExecutionProvider`).

## Final Configuration
- Context length: 256
- Prediction length: 1
- Quantile: 0.5
- Batch size: 1
- Device: CPU
