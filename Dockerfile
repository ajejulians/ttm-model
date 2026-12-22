FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python -m pip install --upgrade pip setuptools wheel

RUN python -m pip install "torch==2.14.0" \
        --index-url https://download.pytorch.org/whl/cpu

RUN python -m pip install \
        "numpy==2.5.3" \
        "pandas==3.0.6" \
        "onnx==1.23.0" \
        "onnxruntime==1.30.0" \
        "scikit-learn==1.9.1" \
        "transformers==5.17.0" \
        "yfinance==1.7.0" \
        "psutil" \
        "accelerate==1.15.0" \
        "einops==0.8.2" \
        "datasets==5.0.1" \
        "Deprecated==3.0.0"

RUN python -m pip install --no-deps "granite-tsfm==0.3.9"

CMD ["python", "-c", "import torch, numpy, pandas, onnx, onnxruntime, transformers, tsfm_public; print('imports OK')"]
