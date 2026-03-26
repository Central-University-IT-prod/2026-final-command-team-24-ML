FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN pip install uv && uv sync --frozen --no-dev

COPY config.yaml main.py ml_common.py ./
COPY pipeline/ pipeline/
COPY artifacts/ artifacts/
COPY casedata/ casedata/

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
