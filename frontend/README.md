# Atlas AI frontend

Minimal React and TypeScript single-page client for Atlas AI. Upload and index
PDF, Markdown, or TXT documentation, review the library, and ask questions that
answer only with verified source quotes.

## Start everything with one command (Windows)

From the repository root, after the one-time setup below:

```powershell
.\scripts\start-local.ps1
```

The launcher starts the backend and Vite, reuses a reachable Ollama, or starts
`ollama serve` when the standard local endpoint is unavailable. It prints the
local URLs and waits. Press Ctrl+C to stop only the process trees it started; a
reused Ollama keeps running. It does not change your PowerShell execution
policy.

It uses fixed loopback ports `127.0.0.1:8000` and `127.0.0.1:5173` with Vite
`--strictPort`; occupied ports are refused, not reused or stopped. It sets
`ATLAS_API_TARGET` only while spawning Vite, so the `/api` proxy targets this
backend even if `.env.local` differs. Backend settings and `local-data/` are
unchanged.

The launcher requires the default tags `qwen3-embedding:0.6b` and
`qwen3:1.7b`, plus any `ATLAS_EMBEDDING_MODEL`/`ATLAS_ANSWER_MODEL` values when
set. It honors `ATLAS_OLLAMA_BASE_URL` and never pulls models. Auto-start is
limited to the standard local Ollama address with an empty or compatible
`OLLAMA_HOST`; otherwise start Ollama manually.

## Requirements

- Windows PowerShell 5.1 or newer for the one-command launcher.
- Python 3.14 virtual environment at `backend/.venv`. One-time setup from
  `backend/`: `uv sync --python 3.14`. `uv` is only needed for setup; the
  launcher runs `backend/.venv\Scripts\python.exe` directly.
- Node.js 24 and installed frontend dependencies. One-time setup from
  `frontend/`: `npm install`.
- Ollama with `qwen3-embedding:0.6b` and `qwen3:1.7b` pulled, for example:
  `ollama pull qwen3-embedding:0.6b` and `ollama pull qwen3:1.7b`.

The manual per-process steps below remain available.

## Start the backend

From the repository root on Windows:

```powershell
cd backend
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Start the frontend

From `frontend/`:

```powershell
npm install
npm run dev
```

Open the Vite URL (default `http://localhost:5173`). Browser calls use the
same-origin path `/api`; Vite proxies it to the backend and strips the `/api`
prefix.

## Configuration

Both development and preview use the same proxy. Set `ATLAS_API_TARGET` to
change the backend target:

```powershell
$env:ATLAS_API_TARGET = "http://127.0.0.1:8000"
npm run dev
```

The default target is `http://127.0.0.1:8000`. Values may also be placed in a
local, git-ignored `.env.local` file.

## Test and build

```powershell
npm test
npm run build
```

`npm test` runs focused Node tests for the typed API layer: same-origin fetch
contracts, multipart upload, JSON asking, preserved abstention and citations,
controlled HTTP errors, network failures, and unexpected payloads.

`npm run build` type-checks with strict TypeScript settings and creates the
production bundle in `dist/`.

## Preview the production build

```powershell
npm run build
npm run preview -- --port 4173
```

Open `http://localhost:4173`. Preview serves the built assets and uses the same
`/api` proxy, so no backend CORS configuration is needed.

## Scope

This task implements upload, document listing, questions, answers, and sources
only. Authentication, chat history, agents, LangGraph, and search changes are
not included.
