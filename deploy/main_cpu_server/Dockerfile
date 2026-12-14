FROM python:3.12-slim

ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEMUCS_MODE=remote

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

COPY deploy/main_cpu_server/requirements.txt /app/requirements-cpu.txt
RUN pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r /app/requirements-cpu.txt && \
    pip install --no-cache-dir -i "${PIP_INDEX_URL}" --no-deps basic-pitch>=0.4.0

COPY backend /app/backend
COPY frontend /app/frontend
COPY run.py /app/run.py

EXPOSE 8000

CMD ["python3", "run.py"]
