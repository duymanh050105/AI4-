FROM vllm/vllm-openai:latest

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    VLLM_USE_FLASHINFER_SAMPLER=0 \
    APP_MODE=ui \
    INFER_BACKEND=auto

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY agent/ /app/agent/
COPY cards/ /app/cards/
COPY data/ /app/data/
COPY index/ /app/index/
COPY eval/ /app/eval/
COPY scripts/ /app/scripts/
COPY serve/ /app/serve/
COPY run.py ui_app.py /app/

RUN chmod +x /app/serve/*.sh

EXPOSE 8080

ENTRYPOINT ["bash", "/app/serve/entrypoint.sh"]
