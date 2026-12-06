FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.9.10

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project

COPY src/ ./src/
COPY policies/ ./policies/
COPY sample_data/ ./sample_data/
COPY .streamlit/ ./.streamlit/
COPY streamlit_app.py ./

RUN uv sync --frozen

EXPOSE 8501

CMD ["sh", "-c", "uv run streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port ${PORT:-8501}"]
