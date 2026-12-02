# Retrieval and answer-quality evaluations

This directory holds two frozen evaluation sets. The Milestone 1 Task C
starter set is retrieval-only; Milestone 4 Task A adds a 20-case
answer-quality evaluation that exercises the real `POST /ask` path.

## Task C starter retrieval evaluation

### Contents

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

### Run

From `backend/`:

```bash
uv run --no-sync --no-python-downloads python -m evaluation.run
```

The script pins `qwen3-embedding:0.6b` at `http://localhost:11434` and writes a
fresh persistent Chroma store under the git-ignored
`local-data/evaluation/run-<UTC timestamp>-<suffix>/` for every invocation. It
never deletes existing indexes. Ollama must be running with the pinned model
installed.

### Scoring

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

### Valid versus failed runs

Ingestion, label-resolution, or retrieval errors are operational failures. In
that case the script prints `RESULT: INVALID RUN` and exits nonzero; its partial
output must not be reported as a complete baseline. A `RESULT: VALID COMPLETE
BASELINE` run may still contain evidence misses, including a missing labeled
chunk while its document is still covered by another retrieved chunk; both
conditions are reported separately.

### Task C limitations

- Synthetic starter corpus, not the 20-question full product evaluation.
- No answer-generation quality or abstention behavior is measured yet.
- Latencies include cold caches and local model/Ollama variability; they are
  descriptive, not stable benchmark numbers.
- The labels are intentionally frozen. Do not change corpus passages or labels
  after observing scores to improve the result.

## Milestone 4 Task A answer-quality evaluation

`quality_questions.json` freezes 20 cases before model execution:

- **10 direct** single-document questions,
- **5 genuinely multi-document** questions, each with two distinct supporting
  documents and distinct expected chunks,
- **5 unsupported** questions with no evidence labels. These retrieve from the
  shared full synthetic corpus so false grounding is observable rather than
  hidden behind an empty index.

Each answerable case freezes a verbatim evidence passage and short expected
facts. Each case also freezes its scoring rubric. Passages are unique in their
document and longer than the splitter overlap, so each label resolves to exactly
one stored chunk. A case may have at most four evidence targets.

`quality.py` reuses the four frozen corpus documents and the production
`DocumentIngestor`, `DocumentRetriever`, `AnswerService`, system prompt, and
verification/abstention paths. It sends exactly one real in-process
`POST /ask` request per case through FastAPI `TestClient`, overriding only
`main.get_answerer`. It pins `qwen3-embedding:0.6b` and `qwen3:1.7b` at
`http://localhost:11434` and uses one fresh shared corpus store below the
git-ignored `local-data/evaluation/run-<UTC timestamp>-<suffix>/` directory per
invocation. Existing indexes are never deleted.

### Run

From `backend/`:

```bash
uv run --no-sync --no-python-downloads python -m evaluation.quality
```

Run `pytest` before live execution when changing the runner:

```bash
uv run --no-sync --no-python-downloads pytest -q
```

### Scoring

- Mean Recall@4 is the macro mean over the 15 answerable cases, based on
  distinct expected chunk IDs.
- Distinct required-document coverage is reported separately for the five
  multi-document cases, using document IDs and not labeled-chunk retrieval.
- Correct abstention rate is over the five unsupported cases; a correct
  abstention must use the fixed abstention message with no sources.
- Answer correctness uses pre-labeled substantive facts with normalized text
  containment. It is reported separately from mechanical provenance and
  citation checks. Citation metrics use the answered-answerable responses as
  the denominator, so abstentions are not counted as citation successes.
- False abstentions, retrieval evidence misses, failed responses despite
  sufficient retrieved evidence, and operational/validation errors are reported
  separately. A run with operational or validation defects is not a complete
  baseline.
- Manual review is recorded separately and never silently changes the automated
  metrics. Text containment can under-credit a correct alternative passage.

### Valid baseline (Milestone 4 Task A)

The single valid run is at
`local-data/evaluation/run-20261126T024722Z-4b207c06/` (ignored, not tracked).
It indexed 4 documents to 15 chunks in 9.71 s and executed 20/20 requests with
no operational or validation errors. Results:

- Mean Recall@4: **0.900** overall (direct **1.000**, multi-document **0.700**).
- Multi-document distinct coverage: **4/5 complete**, mean **0.900**.
- Correct abstention rate: **0.800** (4/5); u03 returned a boundary quote
  without a duration.
- Answerable correctness: **7 correct, 2 partial, 1 incorrect/unsupported,
  5 abstained**. Direct: 7 correct, 3 abstained. Multi-document: 2 partial,
  1 incorrect, 2 abstained.
- Citation denominator: 10 answered answerable responses; 7 cited every
  expected evidence chunk; expected-chunk citation coverage 0.692 (9/13), and
  citation precision 0.818 (9/11 citations).
- False abstentions: d02, d03, d07, m05. Retrieval evidence misses: m01, m02,
  m04. Failed responses despite sufficient evidence: d02, d03, d07, m03, m05.
- Mean retrieval / generation / total `/ask` latency: **2098 / 8092 /
  10194 ms**. Tokens surfaced: prompt_eval_count 15746, eval_count 12065,
  total_tokens 27811 across 20 calls.
- `pytest -q` before live execution: **37 passed** in 4.50 s (18 third-party
  deprecation warnings). It was not rerun after the two runner-only fixes.

The report contains per-case candidates, exact citations, answers, timing,
token counts, automated flags, and a separate manual review. Two earlier
invocations failed before live answer execution (a frozen quote typo at
preflight; a dependency-override default that FastAPI deep-copied, causing an
`RLock` pickling error). They produced no baseline and are documented in the
valid run's manual review.

### Limitations

- Synthetic four-document corpus and one small local model; descriptive, not a
  general benchmark.
- Fact containment is conservative; manual review found no alternative
  supporting passage that should change the automated scores in this run.
- The fixed abstention response is also used for invalid model JSON, so
  response-level false abstentions mix deliberate abstention and fail-closed
  output.
- Citation/provenance verification proves only that quotes are exact retrieved
  substrings; it does not prove relevance, sufficiency, or factual truth.
- Latencies and token counts include local cold-cache and model-load variation.
