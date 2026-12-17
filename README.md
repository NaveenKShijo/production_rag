# Production RAG

Production-oriented RAG application. Phases 1 through 3 establish local infrastructure, document
schemas, hybrid vector indexing, ingestion, and grounded question answering.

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

## Grounded Q&A

Set `VOYAGE_API_KEY` and `LLM_API_KEY` in `.env` before querying. Generation uses Groq
`openai/gpt-oss-120b`; `LLM_MODEL` and `LLM_API_BASE_URL` are configurable, and `LLM_PROVIDER` is
currently set to `groq`. `RERANK_THRESHOLD` defaults to `0.35`. Queries below that Voyage reranking
score threshold return an explicit abstention without calling the generator.

- `POST /api/v1/query` accepts `{ "query": "...", "chat_history": [], "document_ids": [] }`.
- Follow-up queries are rewritten using their recent conversation history. Search uses a single
  Qdrant dense and BM25 prefetch with reciprocal-rank fusion, followed by Voyage `rerank-2`.
- Responses contain `answer`, `abstained`, and citations. Inline `[doc N]` labels match each
  citation's numeric `doc_id`; citation records include the source filename, page, section, snippet,
  and reranker score.
- The generator sees only hydrated parent passages. Missing, malformed, or uncited model responses
  fail closed with an abstention.
