FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libgdal-dev && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml /app/pyproject.toml
COPY satquery /app/satquery
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \n    && pip install --no-cache-dir .

EXPOSE 8000
CMD ["uvicorn", "satquery.app:app", "--host", "0.0.0.0", "--port", "8000"]
