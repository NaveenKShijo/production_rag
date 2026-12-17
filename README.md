# Production RAG

Production-oriented RAG application. Phases 1 and 2 establish local infrastructure, document
schemas, hybrid vector indexing, and the ingestion API.

## Local setup

1. Copy `.env.example` to `.env` and set a local PostgreSQL password. Add API credentials only when
   those integrations are used.
2. Start the databases with `docker compose up -d --wait`.
3. From `backend/`, install dependencies and apply the schema:

   ```sh
   uv sync
   uv run alembic upgrade head
   uv run python -m rag_system.db.qdrant_setup
   uv run uvicorn rag_system.api.main:app --host 0.0.0.0 --port 8000
   ```

4. Check `http://localhost:8000/api/v1/health`. It returns HTTP 200 when PostgreSQL and Qdrant are
   reachable, and HTTP 503 with per-service status otherwise.

## Document ingestion

Set `UNSTRUCTURED_API_URL`, `UNSTRUCTURED_API_KEY`, and `VOYAGE_API_KEY` in `.env` before uploading.
The generation API key is not used by ingestion.

- `POST /api/v1/documents/upload` accepts one PDF, DOCX, or TXT file as multipart field `file` and
  returns its id and ingestion status. Identical file bytes return the existing document record.
- `GET /api/v1/documents` lists records and their current ingestion statuses.
- `DELETE /api/v1/documents/{document_id}` removes the document and its parent passages, then removes
  or updates shared Qdrant child points.

PII is redacted locally before parent chunks are stored or child chunks are embedded. The original
upload bytes are processed in memory and are not persisted.
