FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md .env.example ./
COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/

RUN pip install --no-cache-dir -e .

EXPOSE 8090 8091

CMD ["python", "-m", "src.cli", "ui", "--host", "0.0.0.0", "--port", "8090"]
