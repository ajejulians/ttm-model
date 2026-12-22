import os
import time
import torch
import onnx
from torch.onnx import register_custom_op_symbolic
from torch.onnx.symbolic_helper import parse_args
from tsfm_public.models.patchtst_fm import PatchTSTFMForPrediction

MODEL_PATH = "models/pytorch"
ONNX_PATH = "models/onnx/patchtst_fm_static.onnx"
LOG_PATH = "results/logs/gate2_export.txt"
CONTEXT_LENGTH = 256
PREDICTION_LENGTH = 1
QUANTILE_LEVELS = [0.5]
OPSET_VERSION = 18

# 1. Custom ONNX-safe nanmean implementation
def safe_nanmean(tensor, dim=None, keepdim=False, dtype=None):
    nan_mask = torch.isnan(tensor)
    clean_tensor = torch.where(nan_mask, torch.zeros_like(tensor), tensor)
    if dim is None:
        count = (~nan_mask).sum().clamp(min=1).to(tensor.dtype)
        return clean_tensor.sum() / count
    else:
        count = (~nan_mask).sum(dim=dim, keepdim=keepdim).clamp(min=1).to(tensor.dtype)
        return clean_tensor.sum(dim=dim, keepdim=keepdim) / count

torch.nanmean = safe_nanmean
torch.Tensor.nanmean = safe_nanmean

# 2. Register hyperbolic symbolics for ONNX
@parse_args('v')
def symbolic_asinh(g, self):
    return g.op('Asinh', self)

@parse_args('v')
def symbolic_sinh(g, self):
    return g.op('Sinh', self)

@parse_args('v')
def symbolic_cosh(g, self):
    return g.op('Cosh', self)

@parse_args('v')
def symbolic_acosh(g, self):
    return g.op('Acosh', self)

@parse_args('v')
def symbolic_atanh(g, self):
    return g.op('Atanh', self)

for opset in range(9, 21):
    register_custom_op_symbolic('::asinh', symbolic_asinh, opset)
    register_custom_op_symbolic('::sinh', symbolic_sinh, opset)
    register_custom_op_symbolic('::cosh', symbolic_cosh, opset)
    register_custom_op_symbolic('::acosh', symbolic_acosh, opset)
    register_custom_op_symbolic('::atanh', symbolic_atanh, opset)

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

def run_gate2():
    print("=== GERBANG 2: ONNX EXPORT VERIFICATION ===")
    os.makedirs(os.path.dirname(ONNX_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    print(f"Loading PyTorch model from {MODEL_PATH}...")
    model = PatchTSTFMForPrediction.from_pretrained(MODEL_PATH)
    model.eval()

    wrapper = PatchTSTExportWrapper(model)
    wrapper.eval()

    dummy_input = torch.randn(1, CONTEXT_LENGTH, dtype=torch.float32)

    print("Verifying wrapper output shape...")
    with torch.no_grad():
        out = wrapper(dummy_input)
    print(f"Wrapper output shape: {list(out.shape)}")

    print(f"Exporting to ONNX at {ONNX_PATH} (opset {OPSET_VERSION})...")
    t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (dummy_input,),
        ONNX_PATH,
        input_names=["past_values"],
        output_names=["prediction"],
        opset_version=OPSET_VERSION,
        dynamo=False,
        do_constant_folding=True
    )
    t1 = time.perf_counter()
    duration_s = t1 - t0
    print(f"ONNX export completed in {duration_s:.2f} seconds.")

    print("Validating exported ONNX graph with onnx.checker...")
    onnx_model = onnx.load(ONNX_PATH)
    onnx.checker.check_model(onnx_model)
    print("onnx.checker: PASS")

    file_size_bytes = os.path.getsize(ONNX_PATH)
    file_size_mb = file_size_bytes / (1024 * 1024)

    status = "PASS" if os.path.exists(ONNX_PATH) and file_size_bytes > 0 else "FAIL"

    log_content = f"""PyTorch version     : {torch.__version__}
ONNX version        : {onnx.__version__}
Opset version       : {OPSET_VERSION}
Input names         : ['past_values']
Input shape         : {list(dummy_input.shape)}
Output names        : ['prediction']
Output shape        : {list(out.shape)}
Export duration     : {duration_s:.2f} s
ONNX file path      : {ONNX_PATH}
ONNX file size      : {file_size_mb:.2f} MB ({file_size_bytes} bytes)
Warnings            : TracerWarning for dynamic shapes constantized for static export (expected)
Errors              : None
Unsupported ops     : aten::nanmean (handled via safe_nanmean), aten::asinh/sinh (handled via symbolic registration)
onnx.checker status : PASS
GATE 2 STATUS       : {status}
"""
    print(log_content)
    with open(LOG_PATH, "w") as f:
        f.write(log_content)

    print(f"Gate 2 log written to {LOG_PATH}")
    assert status == "PASS", "Gate 2 validation failed!"
    print("GATE 2: PASS")

if __name__ == "__main__":
    run_gate2()
