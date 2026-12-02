# Architecture

**Implemented:** A React/TypeScript/Vite client in `frontend/` calls a single Python/FastAPI backend over a typed API. The client is one page for document upload, library listing, questions, extractive answers, and verified sources. It keeps retrieval and model calls behind backend boundaries; no credentials reach the browser.

## Frontend

- `src/api.ts` owns typed API calls and response validation, and `src/errors.ts` owns the user-facing `ApiError`; React components do not call `fetch` directly.
- Browser calls use the same-origin `/api` prefix. Vite development and preview both proxy `/api` to `http://127.0.0.1:8000` by default (configurable with `ATLAS_API_TARGET`) and strip the prefix, avoiding browser CORS configuration.
- Local React state only, with no state library. Upload/library and ask/answer/sources are split into small components with loading, success, empty, error, and abstention states, live status notices, labelled controls, keyboard focus handling, and responsive CSS.
- Node 24 built-in tests exercise the plain TypeScript API module with injected `fetch`; typings are strict and the production build is static.

## API contract

- `GET /documents` returns an array of `{document_id, filename, format, chunk_count, status, created_at}`.
- `POST /documents` accepts multipart form field `file` and returns `201` with one document summary.
- `POST /search` accepts `{query}` and returns up to four ranked hits.
- `POST /ask` accepts `{question}` and returns `{answer, abstained, sources}`; each source carries trusted `document_id`, `chunk_id`, `filename`, `quote`, and optional `page`.

## Backend decisions

- **Providers:** local Ollama embeddings (`qwen3-embedding:0.6b`) and chat (`qwen3:1.7b`), with LangChain used for retrieval and model integration. LangGraph is deferred until explicit multi-step state or branching is required.
- **Storage and persistence:** persistent local Chroma below `local-data/chroma`; no durable user accounts. Local development deployment only.
- **Answering:** extractive and fail-closed. Retrieval metadata is trusted; model-selected quotes must match retrieved text verbatim. The client must never invent or enrich source metadata.

Test with controlled data and model doubles before relying on live providers. Conversation history, authentication, agents, and search changes are out of scope for the current frontend task.
