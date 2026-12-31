FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# EXTRAS=web is the offline demo. EXTRAS=web,rerank adds the cross-encoder reranker,
# with the CPU build of PyTorch so the image does not pull GPU libraries.
ARG EXTRAS=web
COPY pyproject.toml README.md LICENSE ./
COPY biomed_rag ./biomed_rag
RUN if echo "$EXTRAS" | grep -q rerank; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; \
    fi && pip install --no-cache-dir ".[$EXTRAS]"

# Offline by default: extractive answers and LSA embeddings, no key and no download.
ENV RETRIEVER=hybrid EMBEDDINGS=lsa ANSWERER=extractive

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=10 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "biomed_rag.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
