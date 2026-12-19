FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=8 \
    MKL_NUM_THREADS=8

RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ONNX Runtime, no PyTorch needed. Default: CPU (0 GB GPU VRAM, quantized files).
# CUDA build (compose.voice-node.yaml): ORT_PACKAGE="onnxruntime-gpu[cuda,cudnn]",
# which brings its own CUDA and cuDNN wheels; the host needs only the NVIDIA driver
# and the NVIDIA Container Toolkit.
ARG ORT_PACKAGE=onnxruntime
RUN pip install --upgrade pip && \
    pip install \
        "${ORT_PACKAGE}" \
        transformers \
        huggingface_hub \
        numpy \
        librosa \
        soundfile \
        fastapi \
        "uvicorn[standard]"

COPY server.py /app/server.py

EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
