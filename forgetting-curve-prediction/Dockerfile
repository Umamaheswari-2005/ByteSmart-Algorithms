# ---------------------------------------------------------------
# Dockerfile - Forgetting Curve Prediction
# The image holds the CODE only. Data, model (.pkl) and reports are
# written to /data, which you mount as a volume from the host.
# ---------------------------------------------------------------

# Small official Python image (Debian slim). 3.12 matches the version the project was tested on.
FROM python:3.12-slim

# PYTHONDONTWRITEBYTECODE: do not create __pycache__ folders inside the container.
# PYTHONUNBUFFERED: print logs immediately (useful for `docker logs`).
# PIP_NO_CACHE_DIR / PIP_DISABLE_PIP_VERSION_CHECK: keep the image small and quiet.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Create a non-root user (UID/GID 1000) so the container does not run as root.
RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --create-home appuser

# Code lives in /app.
WORKDIR /app

# Copy requirements first so Docker caches the (slow) pip layer until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy the three scripts. The three files import each other, so they must sit in the same folder.
COPY generate_dataset.py train_model.py test_and_infer.py app.py ./

# /data is where the CSV, forgetting_model.pkl and training_report.json are created.
# The scripts use relative paths, so the working directory decides where files go.
RUN mkdir -p /data && chown appuser:appuser /data
WORKDIR /data
VOLUME ["/data"]

# Port used by the Flask API (see the `api` service in docker-compose.yml).
EXPOSE 9000

# Run as the non-root user.
USER appuser

# Every container run is "python <script> <options>". The default shows the evaluation + demo.
ENTRYPOINT ["python"]
CMD ["/app/test_and_infer.py", "--mode", "both"]
