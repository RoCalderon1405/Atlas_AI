"""Milestone 1 Task C starter retrieval evaluation.

The script indexes four frozen synthetic Markdown documents through the
production ``DocumentIngestor``, resolves each frozen evidence label to a
unique stored chunk, and measures Recall@4 with the production
``DocumentRetriever`` against a local Ollama embedding model.

It intentionally does not import ``main`` or start FastAPI. Every invocation
uses a fresh persistent Chroma directory below the ignored
``local-data/evaluation/`` tree and never deletes existing indexes.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import ingest

EVALUATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALUATION_DIR.parent.parent
CORPUS_DIR = EVALUATION_DIR / "corpus"
QUESTIONS_PATH = EVALUATION_DIR / "questions.json"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
OLLAMA_BASE_URL = "http://localhost:11434"

ANSWERABLE_QUERY_COUNT = 4
UNSCORED_QUERY_COUNT = 2


class EvaluationError(Exception):
    """Raised when a run cannot produce a valid evaluation baseline."""


@dataclass(frozen=True)
class Label:
    """One frozen expected-evidence label."""

    document: str
    quote: str


@dataclass(frozen=True)
class Question:
    """One loaded evaluation question."""

    id: str
    query: str
    scored: bool
    kind: str
    expected: tuple[Label, ...]
    note: str


@dataclass(frozen=True)
class StoredChunk:
    """A chunk read back from the persistent store."""

    chunk_id: str
    document_id: str
    filename: str
    text: str


@dataclass(frozen=True)
class ResolvedLabel:
    """A frozen label resolved to exactly one stored chunk."""

    label: Label
    document_id: str
    chunk_id: str


@dataclass
class QueryOutcome:
    """Observed retrieval result for one answerable question."""

    question: Question
    hits: list[ingest.SearchHit]
    latency_ms: float
    matched_labels: list[ResolvedLabel]
    expected_document_pass: dict[str, bool]

    @property
    def recall(self) -> float:
        if not self.question.expected:
            return 0.0
        return len(self.matched_labels) / len(self.question.expected)

    @property
    def evidence_complete(self) -> bool:
        """Whether every labeled evidence chunk appeared in the top four."""
        return len(self.matched_labels) == len(self.question.expected)

    @property
    def complete_document_coverage(self) -> bool:
        """Whether every expected document ID appeared in the top four."""
        return all(self.expected_document_pass.values())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvaluationError(message)


def _short(text: str, limit: int = 110) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _fresh_run_dir() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    return PROJECT_ROOT / "local-data" / "evaluation" / f"run-{stamp}-{suffix}"


def _load_corpus() -> dict[str, str]:
    _require(CORPUS_DIR.is_dir(), f"Corpus directory is missing: {CORPUS_DIR}")
    paths = sorted(path for path in CORPUS_DIR.iterdir() if path.is_file())
    _require(
        len(paths) == 4,
        f"Expected exactly four corpus files, found {len(paths)}.",
    )
    _require(
        all(path.suffix.lower() == ".md" for path in paths),
        "Every corpus file must be Markdown.",
    )
    texts: dict[str, str] = {}
    for path in paths:
        try:
            texts[path.name] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise EvaluationError(
                f"Could not read corpus file {path.name} as UTF-8."
            ) from exc
    return texts


def _load_questions(corpus_texts: dict[str, str], settings: ingest.Settings) -> list[Question]:
    try:
        raw = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationError("questions.json could not be read as valid UTF-8 JSON.") from exc

    _require(isinstance(raw, dict), "questions.json must contain an object.")
    entries = raw.get("questions")
    _require(isinstance(entries, list), "questions.json must contain a questions list.")

    questions: list[Question] = []
    seen_ids: set[str] = set()
    seen_labels: set[tuple[str, str]] = set()
    for entry in entries:
        _require(isinstance(entry, dict), "Every question entry must be an object.")
        question_id = entry.get("id")
        query = entry.get("query")
        scored = entry.get("scored")
        kind = entry.get("kind")
        note = entry.get("note", "")
        expected_entries = entry.get("expected", [])
        _require(
            isinstance(question_id, str) and question_id.strip(),
            "Every question needs a nonblank string id.",
        )
        _require(question_id not in seen_ids, f"Duplicate question id: {question_id}")
        seen_ids.add(question_id)
        _require(
            isinstance(query, str) and query.strip(),
            f"Question {question_id} needs a nonblank query.",
        )
        _require(isinstance(scored, bool), f"Question {question_id} needs scored: true/false.")
        _require(
            isinstance(kind, str) and kind.strip(),
            f"Question {question_id} needs a kind.",
        )
        _require(
            isinstance(expected_entries, list),
            f"Question {question_id} needs an expected list.",
        )
        _require(
            isinstance(note, str),
            f"Question {question_id} note must be a string.",
        )

        labels: list[Label] = []
        for expected_entry in expected_entries:
            _require(
                isinstance(expected_entry, dict),
                f"Question {question_id} has a malformed expected label.",
            )
            document = expected_entry.get("document")
            quote = expected_entry.get("quote")
            _require(
                isinstance(document, str) and document.strip(),
                f"Question {question_id} has a label without a document.",
            )
            _require(
                isinstance(quote, str) and quote.strip(),
                f"Question {question_id} has a label without a quote.",
            )
            _require(
                document in corpus_texts,
                f"Question {question_id} references unknown document {document}.",
            )
            _require(
                corpus_texts[document].count(quote) == 1,
                f"Label quote is not unique in {document}: {_short(quote, 70)}",
            )
            _require(
                len(quote) > settings.chunk_overlap,
                "Label quotes must be longer than the splitter overlap to avoid "
                f"ambiguous duplicate chunk matches: {question_id}",
            )
            _require(
                len(quote) < settings.chunk_size,
                f"Label quote must fit in one chunk: {question_id}",
            )
            pair = (document, quote)
            _require(pair not in seen_labels, f"Duplicate frozen label: {question_id}")
            seen_labels.add(pair)
            labels.append(Label(document=document, quote=quote))

        if scored:
            _require(labels, f"Scored question {question_id} needs expected evidence.")
        else:
            _require(
                not labels,
                f"Unscored question {question_id} must not declare expected evidence.",
            )
        questions.append(
            Question(
                id=question_id,
                query=query,
                scored=scored,
                kind=kind,
                expected=tuple(labels),
                note=note,
            )
        )

    scored_questions = [question for question in questions if question.scored]
    unscored_questions = [question for question in questions if not question.scored]
    _require(
        len(scored_questions) == ANSWERABLE_QUERY_COUNT,
        f"Expected {ANSWERABLE_QUERY_COUNT} answerable questions, "
        f"found {len(scored_questions)}.",
    )
    _require(
        len(unscored_questions) == UNSCORED_QUERY_COUNT,
        f"Expected {UNSCORED_QUERY_COUNT} unscored questions, "
        f"found {len(unscored_questions)}.",
    )

    single_document = [
        question for question in scored_questions if len(question.expected) == 1
    ]
    multi_document = [
        question for question in scored_questions if len(question.expected) > 1
    ]
    _require(
        len(single_document) == 3,
        "Expected exactly three single-document answerable questions.",
    )
    _require(
        len(multi_document) == 1,
        "Expected exactly one multi-document answerable question.",
    )
    multi = multi_document[0]
    _require(
        len({label.document for label in multi.expected}) >= 2,
        "The multi-document question must require at least two distinct documents.",
    )

    evidence_documents = {
        label.document for question in scored_questions for label in question.expected
    }
    _require(
        evidence_documents == set(corpus_texts),
        "Every corpus document must supply frozen evidence for at least one query.",
    )
    return questions


def _print_frozen_labels(questions: list[Question]) -> None:
    print("Frozen evidence labels (loaded and validated before indexing):")
    for question in questions:
        if not question.scored:
            continue
        print(f"  {question.id} [{question.kind}]")
        for label in question.expected:
            print(
                f"    {label.document}: \"{_short(label.quote, 88)}\" "
                f"({len(label.quote)} chars)"
            )


def _ingest_corpus(
    settings: ingest.Settings, corpus_texts: dict[str, str]
) -> tuple[dict[str, ingest.DocumentSummary], int, float]:
    ingestor = ingest.DocumentIngestor(settings)
    summaries: dict[str, ingest.DocumentSummary] = {}
    total_chunks = 0
    started = time.perf_counter()
    print("\nIndexing corpus:")
    for filename in sorted(corpus_texts):
        document_started = time.perf_counter()
        summary = ingestor.ingest(filename, corpus_texts[filename].encode("utf-8"))
        elapsed = time.perf_counter() - document_started
        summaries[filename] = summary
        total_chunks += summary.chunk_count
        print(
            f"  {filename}: document_id={summary.document_id} "
            f"chunks={summary.chunk_count} time={elapsed:.2f}s"
        )
        _require(
            summary.chunk_count > 0,
            f"Ingestion returned zero chunks for {filename}.",
        )
    total_elapsed = time.perf_counter() - started
    _require(
        total_chunks > ingest.DEFAULT_SEARCH_LIMIT,
        "Corpus produced at most four chunks; top-four retrieval would be trivial.",
    )
    print(f"  TOTAL: chunks={total_chunks} indexing_time={total_elapsed:.2f}s")
    return summaries, total_chunks, total_elapsed


def _read_stored_chunks(settings: ingest.Settings) -> list[StoredChunk]:
    client = ingest._get_client(str(settings.data_dir / "chroma"))
    collection = client.get_or_create_collection(
        name=ingest.DOCUMENTS_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    result = collection.get(include=["documents", "metadatas"])
    chunks: list[StoredChunk] = []
    for chunk_id, text, metadata in zip(
        result.get("ids") or [],
        result.get("documents") or [],
        result.get("metadatas") or [],
    ):
        _require(metadata is not None, "Stored chunk is missing metadata.")
        chunks.append(
            StoredChunk(
                chunk_id=str(chunk_id),
                document_id=str(metadata["document_id"]),
                filename=str(metadata["filename"]),
                text=str(text or ""),
            )
        )
    return chunks


def _resolve_labels(
    questions: list[Question],
    summaries: dict[str, ingest.DocumentSummary],
    stored_chunks: list[StoredChunk],
) -> dict[str, list[ResolvedLabel]]:
    summary_documents = {summary.filename: summary for summary in summaries.values()}
    resolved: dict[str, list[ResolvedLabel]] = {}
    print("\nResolved frozen labels:")
    for question in questions:
        if not question.scored:
            continue
        question_labels: list[ResolvedLabel] = []
        for label in question.expected:
            summary = summary_documents.get(label.document)
            _require(
                summary is not None,
                f"Expected document was not indexed: {label.document}",
            )
            matches = [
                chunk
                for chunk in stored_chunks
                if chunk.document_id == summary.document_id and label.quote in chunk.text
            ]
            _require(
                len(matches) == 1,
                f"Expected exactly one stored chunk for {question.id} in "
                f"{label.document}, found {len(matches)} (missing or ambiguous label).",
            )
            question_labels.append(
                ResolvedLabel(
                    label=label,
                    document_id=summary.document_id,
                    chunk_id=matches[0].chunk_id,
                )
            )
            print(
                f"  {question.id}: {label.document} -> "
                f"document_id={summary.document_id} chunk_id={matches[0].chunk_id}"
            )
        _require(
            len({item.document_id for item in question_labels}) == len(question_labels),
            f"Question {question.id} labels must resolve to distinct documents.",
        )
        _require(
            len({item.chunk_id for item in question_labels}) == len(question_labels),
            f"Question {question.id} labels must resolve to distinct chunks.",
        )
        resolved[question.id] = question_labels
    return resolved


def _run_queries(
    questions: list[Question],
    resolved: dict[str, list[ResolvedLabel]],
    settings: ingest.Settings,
) -> list[QueryOutcome]:
    retriever = ingest.DocumentRetriever(settings)
    outcomes: list[QueryOutcome] = []
    print("\nPer-query retrieval:")
    for question in questions:
        if not question.scored:
            print(
                f"  {question.id}: SKIPPED [{question.kind}] (unscored) "
                f"query={question.query!r}"
            )
            continue
        question_labels = resolved[question.id]
        expected_ids = {item.chunk_id for item in question_labels}
        started = time.perf_counter()
        try:
            hits = retriever.search(question.query)
        except Exception as exc:
            raise EvaluationError(
                f"Operational retrieval failure for {question.id}: {exc}"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        hit_ids = {hit.chunk_id for hit in hits}
        hit_document_ids = {hit.document_id for hit in hits}
        matched = [item for item in question_labels if item.chunk_id in hit_ids]
        document_pass = {
            item.label.document: item.document_id in hit_document_ids
            for item in question_labels
        }
        outcome = QueryOutcome(
            question=question,
            hits=hits,
            latency_ms=latency_ms,
            matched_labels=matched,
            expected_document_pass=document_pass,
        )
        outcomes.append(outcome)
        status = "EVIDENCE-PASS" if outcome.evidence_complete else "EVIDENCE-MISS"
        print(f"\n  {question.id}: {status}")
        print(f"    query: {question.query}")
        print(
            "    expected labeled chunks: "
            + ", ".join(item.chunk_id for item in question_labels)
        )
        print(f"    top={len(hits)}:")
        for rank, hit in enumerate(hits, start=1):
            marker = "  <-- expected" if hit.chunk_id in expected_ids else ""
            print(
                f"      {rank}. {hit.chunk_id} [{hit.filename}] "
                f"{_short(hit.excerpt)}{marker}"
            )
        if not hits:
            print("      (no hits)")
        if not outcome.evidence_complete:
            missing = [
                item.chunk_id for item in question_labels if item.chunk_id not in hit_ids
            ]
            print(f"    missing labeled evidence chunks: {', '.join(missing)}")
        coverage = ", ".join(
            f"{document}={'covered' if covered else 'missing'}"
            for document, covered in document_pass.items()
        )
        print(
            f"    document_coverage: [{coverage}] "
            f"complete={outcome.complete_document_coverage}"
        )
        print(
            f"    recall@4={outcome.recall:.2f} "
            f"({len(matched)}/{len(question_labels)}) latency={latency_ms:.0f} ms"
        )
    return outcomes


def _print_metrics(
    outcomes: list[QueryOutcome],
    total_chunks: int,
    indexing_seconds: float,
) -> None:
    recalls = [outcome.recall for outcome in outcomes]
    mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
    latencies = [outcome.latency_ms for outcome in outcomes]
    mean_latency = sum(latencies) / len(latencies) if latencies else 0.0
    evidence_misses = [
        outcome.question.id for outcome in outcomes if not outcome.evidence_complete
    ]

    print("\nMetrics:")
    print(f"  corpus_chunks: {total_chunks}")
    print(f"  indexing_time: {indexing_seconds:.2f} s")
    print(f"  mean_recall_at_4 ({len(outcomes)} answerable queries): {mean_recall:.3f}")
    print(
        "  per_query_recall_at_4: "
        + ", ".join(f"{outcome.question.id}={outcome.recall:.2f}" for outcome in outcomes)
    )
    print(
        "  per_query_document_coverage: "
        + ", ".join(
            f"{outcome.question.id}="
            f"{'complete' if outcome.complete_document_coverage else 'incomplete'}"
            for outcome in outcomes
        )
    )
    print(
        "  per_query_latency_ms: "
        + ", ".join(
            f"{outcome.question.id}={outcome.latency_ms:.0f}" for outcome in outcomes
        )
    )
    print(f"  mean_retrieval_latency_ms: {mean_latency:.0f}")
    for outcome in outcomes:
        if outcome.question.kind != "multi_document":
            continue
        required = ", ".join(
            f"{document}={'covered' if covered else 'missing'}"
            for document, covered in outcome.expected_document_pass.items()
        )
        print(f"  multi_document_required_docs: {required}")
        print(
            "  multi_document_complete_coverage: "
            f"{'yes' if outcome.complete_document_coverage else 'no'}"
        )
    print(
        f"  evidence_misses: {', '.join(evidence_misses) if evidence_misses else 'none'}"
    )
    print("  operational_failures: 0")


def _run() -> int:
    run_dir = _fresh_run_dir()
    print("Atlas AI Milestone 1 Task C retrieval evaluation")
    print(f"  embedding_model: {EMBEDDING_MODEL}")
    print(f"  ollama_base_url: {OLLAMA_BASE_URL}")
    print(f"  persistent_store: {run_dir}")
    settings = ingest.Settings(
        data_dir=run_dir,
        embedding_model=EMBEDDING_MODEL,
        ollama_base_url=OLLAMA_BASE_URL,
    )
    print(
        f"  chunk_size: {settings.chunk_size}, "
        f"chunk_overlap: {settings.chunk_overlap}"
    )

    corpus_texts = _load_corpus()
    questions = _load_questions(corpus_texts, settings)
    _print_frozen_labels(questions)

    summaries, total_chunks, indexing_seconds = _ingest_corpus(settings, corpus_texts)
    stored_chunks = _read_stored_chunks(settings)
    resolved = _resolve_labels(questions, summaries, stored_chunks)
    outcomes = _run_queries(questions, resolved, settings)
    _require(
        len(outcomes) == ANSWERABLE_QUERY_COUNT,
        "All answerable queries must produce an outcome.",
    )
    _print_metrics(outcomes, total_chunks, indexing_seconds)
    print("\nRESULT: VALID COMPLETE BASELINE (evidence misses, if any, are reported above).")
    return 0


def main() -> int:
    try:
        return _run()
    except EvaluationError as exc:
        print(f"\nRESULT: INVALID RUN - operational/evaluation failure: {exc}")
        print("No valid complete baseline was produced by this run.")
        return 1
    except Exception:
        print("\nRESULT: INVALID RUN - unexpected operational failure:")
        traceback.print_exc()
        print("No valid complete baseline was produced by this run.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
