# python:3.12-slim, not 3.11, because xgboost==3.4.1 (pinned below to match
# the version the model was pickled with) requires Python >= 3.12. Slim base
# image keeps the final image small.
FROM python:3.12-slim

WORKDIR /app

# Copy requirements first and install before copying source code, so Docker's
# layer cache can skip the pip install step on rebuilds that only change
# application code.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the actual application code and the pre-trained model.
COPY app/ ./app/
COPY model/ ./model/

# Documents which port the container listens on; still needs -p on `docker run`
# to actually publish it to the host.
EXPOSE 3000
ENV PORT=3000

# Flask binds 0.0.0.0 inside app.py itself - this just starts it.
CMD ["python", "app/app.py"]
