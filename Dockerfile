FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MLFLOW_DISABLE_TELEMETRY=true CTR_ORT_THREADS=1
WORKDIR /app

# Serving needs no torch / lightgbm training stack beyond what the bundle uses
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src/ src/
COPY configs/ configs/

# Mount a bundle at /models/live (or set CTR_MODEL=models:/ctr-model@champion with MLFLOW_TRACKING_URI)
ENV CTR_MODEL=/models/live
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "ctr.serving.app:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "2", "--no-access-log"]
