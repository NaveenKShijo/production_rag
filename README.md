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

For an Unstructured Transform v2 API key, set `UNSTRUCTURED_API_URL` to
`https://transform.unstructured.io/api/v2`. The worker submits a Transform parse job and saves its
job ID so an interrupted ingestion can resume polling it. A legacy Partition API key requires the
Partition API base URL for that account instead. Restart the worker after changing `.env`. For
Transform jobs, use a small file first to check the connection and account billing.

Voyage document embeddings use batches of 32 by default. For rate limits, configure
`VOYAGE_EMBEDDING_BATCH_SIZE`, `VOYAGE_EMBEDDING_BATCH_DELAY_SECONDS`, and
`VOYAGE_EMBEDDING_RATE_LIMIT_RETRIES` in `.env`. A 429 is retried for the current batch with
backoff; if it persists, the document is marked failed so an operator can check account limits.
Batch pacing is per worker, so concurrent workers and queries still share the provider's quota.

- `POST /api/v1/documents/upload` accepts one PDF, DOCX, or TXT file as multipart field `file` and
  returns its id and ingestion status. Identical file bytes in the same session return the existing record.
- `GET /api/v1/documents` lists records and their current ingestion statuses.
- `DELETE /api/v1/documents/{document_id}` removes the document and its parent passages, then removes
  or updates shared Qdrant child points.

PII is redacted before parent chunks are stored or child chunks are embedded. Original uploads are
stored in the configured private GCS bucket for the worker to process.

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
- The generator sees only hydrated parent passages. If an otherwise valid answer has no inline
  citations, the generator asks the model once to add citations supported by those passages.
  Missing, malformed, or still uncited responses fail closed with an abstention. The retry can add
  one LLM call to query latency and cost.

## Tracing and evaluation

When `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, `/api/v1/query` records a Langfuse
trace with query rewriting, Qdrant hybrid retrieval, Voyage rerank scores, abstention decisions,
the assembled grounded prompt, and LLM latency and token usage. Generation validation records the
specific rejection reason; a citation retry is recorded separately when needed. Tracing stays
disabled when either key is unset; telemetry errors do not fail the query. Set `LANGFUSE_HOST` when
using a self-hosted instance.

The golden query set and live-corpus evaluator are in `backend/evals/`. Update its references to
match the documents in the indexed test corpus before using it as a release gate. Install the eval
dependencies and run it from `backend/`:

```sh
uv sync --group eval
uv run python -m evals.run_eval --check-thresholds
```

The script prints Faithfulness, Context Recall, Context Precision, Abstention Accuracy, True
Refusal Rate, and False Refusal Rate. Faithfulness and context metrics are calculated over
answerable examples; refusal metrics cover the complete golden set. Defaults for the regression
thresholds are `0.80` Faithfulness and `0.90` Abstention Accuracy. Override them with
`RAG_EVAL_MIN_FAITHFULNESS` and `RAG_EVAL_MIN_ABSTENTION_ACCURACY`. To run the same gate in pytest,
set `RAG_EVAL_RUN=1` and run `uv run pytest tests/test_eval_thresholds.py`.

## Frontend

The Vite app lives in `frontend/`. For local development:

```sh
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Set `VITE_API_BASE_URL` to the backend origin. For Vercel, select `frontend/` as the project root
and define `VITE_API_BASE_URL` in the project environment. Add the deployed frontend origin to the
backend `CORS_ORIGINS` JSON array. Requests carry an anonymous session token in a header.

## Background ingestion and cloud configuration

Original documents are stored in the configured private GCS bucket in both environments. Locally,
create a development bucket and grant your development identity access. Install the Google Cloud
CLI, run `gcloud auth application-default login`, and set `GCS_BUCKET` in `.env`. Google client
libraries use Application Default Credentials; on Cloud Run, attach a service account with the
appropriate bucket permissions. Do not put a service-account key in the source tree or container.

Run `docker compose up -d --wait` to start local PostgreSQL, Qdrant, and Redis. After `uv sync` and
`uv run alembic upgrade head`, run the API as described above and start a separate worker:

```sh
cd backend
uv run celery -A rag_system.jobs.celery_app:app worker --loglevel=INFO
```

The frontend creates an anonymous browser-session token and includes it in API requests. Shared
seed documents and that session's uploads can be queried; uploads from other sessions cannot be
listed, deleted, or searched. The token lives in browser session storage. Its loss ends access to
that browser's uploads. The backend stores a hash of the token, not the token itself.

To import shared documents, upload PDF, DOCX, or TXT files to the GCS prefix configured by
`GCS_SEED_PREFIX` (default `seed/`), then run:

```sh
cd backend
uv run python -m rag_system.jobs.import_seed
```

The importer snapshots each source object, registers it, and queues ingestion. Running it again
skips unchanged objects; changed objects are replaced. Deleting a source from the seed prefix does
not automatically delete the indexed copy. The original upload and snapshot are private bucket
objects. Existing documents created before migration have no ownership or source object and are
inaccessible; reimport them to make them available.

Run the following maintenance command at least every 10 minutes, for example using Cloud Scheduler
to execute a Cloud Run Job. It republishes pending or interrupted jobs and removes anonymous
sessions and their files, records, and indexed data after `SESSION_RETENTION_DAYS` (default 7)
days of inactivity. Cleanup occurs when maintenance runs, so the retention deadline is approximate.

```sh
cd backend
uv run python -m rag_system.jobs.maintenance
```

For Cloud Run, build `backend/Dockerfile` and deploy the same image to an API service and worker
pool. The default image command starts the API; override the worker command with
`celery -A rag_system.jobs.celery_app:app worker --loglevel=INFO`. Set `DATABASE_URL` to the Cloud
SQL connection, `QDRANT_URL` and `QDRANT_API_KEY` to the Qdrant Cloud cluster, `REDIS_URL` to
Memorystore, and `GCS_BUCKET` to the production bucket. Configure VPC connectivity for Redis,
service identities and IAM, Secret Manager for secrets, and the Vercel origin in `CORS_ORIGINS`.
Run the Alembic migration and Qdrant setup against the production services before accepting traffic.
Cloud resources, scheduler, and deployment are not created by this repository.
