FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.2.6
WORKDIR /app
COPY example.csv /app/example.csv
RUN touch /app/decoder.py && mkdir -p /logs/artifacts
