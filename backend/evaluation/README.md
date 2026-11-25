# Task C starter retrieval evaluation

This directory holds a small, frozen retrieval-evaluation starter set for
Milestone 1 Task C. It is **not** the full product evaluation: it has four
answerable synthetic queries, does not exercise answer generation, and the two
insufficient-evidence prompts are deliberately unscored.

## Contents

- `corpus/` contains four original synthetic Markdown documents. Together they
  produce more than four chunks at the production splitter settings
  (`chunk_size=1000`, `chunk_overlap=150`), so top-four retrieval is not trivial.
- `questions.json` freezes four answerable queries and two unscored
  insufficient-evidence queries before indexing starts. Each answerable query
  carries filename plus a verbatim passage from that document. Target passages
  are longer than the splitter overlap, so a passage can belong to only one
  stored chunk.
- `run.py` indexes the corpus through the production `DocumentIngestor`, reads
  the stored chunks back to resolve each label to a unique chunk ID, and queries
  through the production `DocumentRetriever`. It does not import `main`, start
  FastAPI, or call the HTTP API.

## Run

From `backend/`:

```bash
uv run --no-sync --no-python-downloads python -m evaluation.run
```

The script pins `qwen3-embedding:0.6b` at `http://localhost:11434` and writes a
fresh persistent Chroma store under the git-ignored
`local-data/evaluation/run-<UTC timestamp>-<suffix>/` for every invocation. It
never deletes existing indexes. Ollama must be running with the pinned model
installed.

## Scoring

- A query's Recall@4 is the number of its expected evidence chunks present in
  the top four results divided by the number of expected evidence chunks. This
  remains a chunk-level metric.
- Evidence completeness is separate: an `EVIDENCE-PASS` requires every labeled
  evidence chunk to appear in the top four; otherwise the query is an
  `EVIDENCE-MISS`, and the missing labeled chunk IDs are printed.
- Document coverage is also separate from evidence recall. It compares each
  expected document ID with the `document_id` of every returned hit, so any
  chunk from that document counts as coverage even if the labeled chunk missed.
- For the multi-document query, complete document coverage requires every
  required document ID to appear in the top four. This is reported explicitly
  and is independent of whether all labeled chunks were retrieved.
- Mean Recall@4 is the arithmetic mean over the four answerable queries.
- The two `insufficient_evidence` prompts are skipped and not part of any
  metric.

The output reports per-query recalls, evidence-miss status, distinct document
coverage, multi-document complete coverage, missing labeled chunk IDs when
applicable, top chunk IDs with short excerpts, per-query retrieval latency
(including query embedding), indexing time, and total corpus chunk count.

## Valid versus failed runs

Ingestion, label-resolution, or retrieval errors are operational failures. In
that case the script prints `RESULT: INVALID RUN` and exits nonzero; its partial
output must not be reported as a complete baseline. A `RESULT: VALID COMPLETE
BASELINE` run may still contain evidence misses, including a missing labeled
chunk while its document is still covered by another retrieved chunk; both
conditions are reported separately.

## Limitations

- Synthetic starter corpus, not the 20-question full product evaluation.
- No answer-generation quality or abstention behavior is measured yet.
- Latencies include cold caches and local model/Ollama variability; they are
  descriptive, not stable benchmark numbers.
- The labels are intentionally frozen. Do not change corpus passages or labels
  after observing scores to improve the result.
