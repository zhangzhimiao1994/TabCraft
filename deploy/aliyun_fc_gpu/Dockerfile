FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/app/.cache/torch \
    HF_HOME=/app/.cache/hf

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r /app/requirements.txt

# Pre-bake Meta Demucs htdemucs_6s weights (~55 MB) into the image for fast FC cold starts
RUN python3 -c "from demucs.pretrained import get_model; get_model('htdemucs_6s')"

COPY fc_app.py /app/fc_app.py

EXPOSE 9000

CMD ["uvicorn", "fc_app:app", "--host", "0.0.0.0", "--port", "9000", "--workers", "1"]
