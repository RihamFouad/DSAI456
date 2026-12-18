FROM python:3.11-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-lock.txt ./
# Install the CPU wheel, then use the project's existing version lock for other dependencies.
RUN pip install --no-cache-dir torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu \
    && sed '/^torch==/d' requirements-lock.txt > /tmp/constraints.txt \
    && pip install --no-cache-dir -r requirements.txt -c /tmp/constraints.txt \
    && pip check \
    && rm /tmp/constraints.txt

COPY README.md ./
COPY src/ src/
COPY scripts/ scripts/
COPY tests/ tests/
COPY configs/ configs/
COPY docs/ docs/

# Only the selected trained adapter, base model, sample and saved research results are bundled.
COPY data/models/whisper-small/ data/models/whisper-small/
COPY data/whisper_lora/adapter/ data/whisper_lora/adapter/
COPY data/whisper_lora/training_curve.png data/whisper_lora/train_results.json data/whisper_lora/trainer_state.json data/whisper_lora/
COPY data/baseline/test/ data/baseline/test/
COPY data/whisper_lora/evaluation/test/ data/whisper_lora/evaluation/test/
COPY data/comparison/ data/comparison/
COPY data/error_analysis/ data/error_analysis/
COPY data/demo_samples/arzen_dev_sample.wav data/demo_samples/reference.txt data/demo_samples/

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp XDG_CACHE_HOME=/tmp/cache HF_HOME=/tmp/hf \
    TORCH_HOME=/tmp/torch NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/mpl \
    GRADIO_TEMP_DIR=/tmp/gradio GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4

RUN useradd -m -u 10001 runner \
    && mkdir -p /data /out \
    && chown runner:runner /out
USER runner

EXPOSE 7860
ENTRYPOINT ["python", "-B", "/app/scripts/caption_demo.py", "--host", "0.0.0.0", "--port", "7860", "--cpu", "--input-dir", "/data", "--output-dir", "/out"]
