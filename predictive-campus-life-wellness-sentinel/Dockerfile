FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/app.py app/runtime.py ./
COPY predictive-campus-life-wellness-sentinel-consumer.py ./consumer.py
COPY Models/predictive-campus-life-wellness-sentinel-model.pkl ./Models/predictive-campus-life-wellness-sentinel-model.pkl

RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 9102

CMD ["gunicorn", "--bind", "0.0.0.0:9102", "--workers", "2", "--timeout", "60", "--worker-class", "uvicorn.workers.UvicornWorker", "app:app"]
