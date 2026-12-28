# Hugging Face Docker Space — backend (slim build, no torch/OCR/whisper).
# HF Spaces requires the Dockerfile at the REPO ROOT and the app to listen
# on PORT (7860 by default). Secrets (API_KEY, APP_ACCESS_TOKEN,
# ALLOWED_ORIGINS, ...) are injected as Space environment
# variables — never bake them into the image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY backend/requirements-slim.txt ./requirements-slim.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-slim.txt

COPY backend/app ./app
COPY samples/sample_regulation.docx /samples/sample_regulation.docx

RUN mkdir -p /app/data /app/uploads /app/chroma_db /app/bm25_index

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
