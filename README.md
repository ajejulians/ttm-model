# PatchTST-FM PyTorch & ONNX Runtime Feasibility Study

Studi kelayakan teknis pengujian model pretrained foundation time-series **PatchTST-FM** (`ibm-granite/granite-timeseries-patchtst-fm-r1`) untuk inferensi PyTorch Native dan ONNX Runtime.

## Struktur Direktori

```text
.
├── models/
│   ├── pytorch/            # Bobot pretrained safetensors & config
│   └── onnx/               # Model hasil ekspor ONNX static
├── data/
│   ├── raw/                # Data historis emiten saham (BBCA, BBRI, BMRI, BBNI)
│   └── processed/          # Sequence windows berukuran [20, 256]
├── scripts/
│   ├── gate1_pytorch_inference.py       # Gerbang 1: PyTorch Inference
│   ├── gate2_export_onnx.py             # Gerbang 2: ONNX Export & Validation
│   ├── gate3_onnxruntime_inference.py   # Gerbang 3: ONNX Runtime Inference
│   ├── prepare_stock_data.py            # Download & windowing data saham
│   ├── gate4_fidelity_test.py           # Gerbang 4: Numerical Fidelity Test
│   └── smoke_benchmark.py               # Smoke Benchmark (PyTorch vs ONNX Runtime)
├── results/
│   ├── environment.txt                  # Catatan spesifikasi hardware & library
│   ├── logs/                            # Log eksekusi Gerbang 1, 2, 3
│   ├── fidelity/                        # CSV hasil pengujian fidelity (120 sampel)
│   ├── benchmark/                       # CSV hasil benchmark perbandingan
│   └── final_decision.md                # Laporan keputusan GO / NO-GO
├── requirements.txt
└── README.md
```

## Hasil Empat Gerbang

| Gerbang | Pengujian | Hasil | Keterangan |
|---|---|---|---|
| **Gerbang 1** | PyTorch Native Inference | **PASS** | 10/10 run sukses, output finite, tanpa NaN/Inf |
| **Gerbang 2** | ONNX Export & Validation | **PASS** | Ukuran file ONNX: 368.79 MB, `onnx.checker` lolos |
| **Gerbang 3** | ONNX Runtime Inference | **PASS** | Session CPUExecutionProvider stabil, 10/10 run sukses |
| **Gerbang 4** | Numerical Fidelity | **PASS** | 120/120 sampel lolos `np.allclose(rtol=1e-4, atol=1e-5)` (100%) |

## Ringkasan Benchmark

- **PyTorch Native Latency (Mean)**: `219.28 ms` | Memory RSS: `1478.90 MB`
- **ONNX Runtime Latency (Mean)**: `82.94 ms` | Memory RSS: `872.73 MB`
- **Speedup**: **2.64x** lebih cepat dengan **40.99%** efisiensi penggunaan RAM pada CPU.

## Status Kelayakan

**Keputusan: GO** — Model `ibm-granite/granite-timeseries-patchtst-fm-r1` layak dan valid untuk dikunci sebagai *workload* utama penelitian skripsi.
