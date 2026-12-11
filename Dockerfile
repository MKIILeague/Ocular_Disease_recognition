FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    ODIR_PUBLIC_DEMO=1

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && python -m pip check

COPY app.py .
COPY .streamlit/config.toml .streamlit/config.toml
COPY evaluation/thresholds.csv evaluation/thresholds.csv
COPY knowledge/odir_clinical_kb.json knowledge/odir_clinical_kb.json
COPY scripts/ scripts/
COPY src/ src/

RUN useradd --create-home --uid 1000 demo && mkdir /app/checkpoints
USER demo
ENV HOME=/home/demo
EXPOSE 7860
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true"]
