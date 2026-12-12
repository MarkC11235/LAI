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

# Quantized ONNX Runtime CPU (0 GB GPU VRAM, no PyTorch needed)
RUN pip install --upgrade pip && \
    pip install \
        onnxruntime \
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
