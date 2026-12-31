FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY biomed_rag ./biomed_rag
RUN pip install --no-cache-dir ".[web]"

# Offline by default: extractive answers and LSA embeddings, no key and no download.
ENV RETRIEVER=hybrid EMBEDDINGS=lsa ANSWERER=extractive

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "biomed_rag.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
