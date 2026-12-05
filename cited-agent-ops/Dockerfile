FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md .env.example ./
COPY src/ ./src/
COPY samples/ ./samples/
COPY tests/ ./tests/

RUN pip install --no-cache-dir -e .

RUN mkdir -p /app/data

EXPOSE 8080 8081 8082

CMD ["python", "-m", "src.cli", "ui", "--host", "0.0.0.0", "--port", "8080"]
