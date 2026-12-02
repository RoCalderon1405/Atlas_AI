"""Milestone 4 Task A answer-quality evaluation.

This runner exercises the real in-process ``POST /ask`` endpoint against the
production answer service, production system prompt, actual local Ollama
embedding and chat models, and a shared fresh index of the four frozen
synthetic corpus documents. Exactly one request is sent per frozen case.

The frozen dataset (``quality_questions.json``) contains 10 direct, 5 genuinely
multi-document, and 5 unsupported questions. Unsupported questions retrieve
from the full corpus so false grounding is observable. Expected facts and
per-case rubrics are validated before any model call. Scoring is deliberately
transparent text containment plus retrieval/citation checks; semantic quality
is reviewed separately and never silently folded into the automated metrics.

Every run writes a fresh store and per-case report below the git-ignored
``local-data/evaluation/`` tree. No production, test, corpus, or tracked file
is modified by the runner.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from langchain_ollama import ChatOllama

import ingest
import main as app_main
from answer import ABSTAIN_ANSWER, AnswerService
from evaluation import live_answer as prior
from evaluation import run as frozen

QUALITY_DIR = Path(__file__).resolve().parent
DATASET_PATH = QUALITY_DIR / "quality_questions.json"

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
ANSWER_MODEL = "qwen3:1.7b"
OLLAMA_BASE_URL = "http://localhost:11434"

DIRECT_COUNT = 10
MULTI_COUNT = 5
UNSUPPORTED_COUNT = 5
ANSWERABLE_COUNT = DIRECT_COUNT + MULTI_COUNT
TOTAL_COUNT = ANSWERABLE_COUNT + UNSUPPORTED_COUNT
MAX_EVIDENCE_TARGETS = 4

TOKEN_KEYS = (
    "prompt_eval_count",
    "eval_count",
    "prompt_tokens",
    "completion_tokens",
    "input_tokens",
    "output_tokens",
    "total_tokens",
)

FACTUAL_VALUES = (
    "correct",
    "partial",
    "incorrect_or_unsupported",
    "abstained",
    "not_assessable",
)


class EvaluationError(Exception):
    """Raised when the run cannot produce a valid quality baseline."""


@dataclass(frozen=True)
class Evidence:
    document: str
    quote: str


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    query: str
    expected_facts: tuple[str, ...]
    rubric: str
    evidence: tuple[Evidence, ...]
    required_documents: tuple[str, ...]
    note: str


@dataclass(frozen=True)
class ResolvedEvidence:
    evidence: Evidence
    document_id: str
    chunk_id: str


@dataclass
class CaseResult:
    case: Case
    resolved: tuple[ResolvedEvidence, ...]
    status: int | None = None
    body: dict[str, Any] | None = None
    response_text: str = ""
    total_ms: float = 0.0
    retrieval_ms: float = 0.0
    retrieval_calls: int = 0
    retrieval_error: str | None = None
    generation_ms: float = 0.0
    generation_calls: int = 0
    generation_error: str | None = None
    token_counts: dict[str, int] = field(default_factory=dict)
    hits: list[ingest.SearchHit] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    exception: str | None = None
    assessment: dict[str, Any] = field(default_factory=dict)
    review_flags: list[str] = field(default_factory=list)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvaluationError(message)


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprints() -> tuple[str, dict[str, str], str]:
    dataset_sha = _sha256(DATASET_PATH)
    corpus_files = {
        path.name: _sha256(path)
        for path in sorted(frozen.CORPUS_DIR.iterdir())
        if path.is_file()
    }
    digest = hashlib.sha256()
    for name, value in corpus_files.items():
        digest.update(name.encode("utf-8"))
        digest.update(value.encode("ascii"))
    return dataset_sha, corpus_files, digest.hexdigest()


# ---------------------------------------------------------------------------
# Frozen dataset loading and validation
# ---------------------------------------------------------------------------


def _load_cases(
    corpus_texts: dict[str, str], settings: ingest.Settings
) -> tuple[list[Case], str]:
    try:
        raw_text = DATASET_PATH.read_text(encoding="utf-8")
        raw = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            "quality_questions.json could not be read as valid UTF-8 JSON."
        ) from exc

    _require(isinstance(raw, dict), "quality_questions.json must contain an object.")
    entries = raw.get("cases")
    _require(isinstance(entries, list), "quality_questions.json needs a cases list.")

    cases: list[Case] = []
    seen_ids: set[str] = set()
    seen_labels: set[tuple[str, str]] = set()

    for entry in entries:
        _require(isinstance(entry, dict), "Every case must be an object.")
        case_id = entry.get("id")
        group = entry.get("group")
        query = entry.get("query")
        facts = entry.get("expected_facts")
        rubric = entry.get("rubric")
        evidence_entries = entry.get("evidence")
        required_documents = entry.get("required_documents")
        note = entry.get("note", "")

        _require(
            isinstance(case_id, str) and case_id.strip(),
            "Every case needs a nonblank string id.",
        )
        _require(case_id not in seen_ids, f"Duplicate case id: {case_id}")
        seen_ids.add(case_id)
        _require(
            group in {"direct", "multi_document", "unsupported"},
            f"Case {case_id} has an unknown group: {group!r}",
        )
        _require(
            isinstance(query, str) and query.strip(),
            f"Case {case_id} needs a nonblank query.",
        )
        _require(
            isinstance(rubric, str) and rubric.strip(),
            f"Case {case_id} needs a nonblank scoring rubric.",
        )
        _require(
            isinstance(note, str),
            f"Case {case_id} note must be a string.",
        )
        _require(
            isinstance(facts, list),
            f"Case {case_id} needs an expected_facts list.",
        )
        _require(
            all(isinstance(fact, str) and fact.strip() for fact in facts),
            f"Case {case_id} has a blank or non-string expected fact.",
        )
        _require(
            isinstance(evidence_entries, list),
            f"Case {case_id} needs an evidence list.",
        )
        _require(
            isinstance(required_documents, list)
            and all(
                isinstance(document, str) and document.strip()
                for document in required_documents
            ),
            f"Case {case_id} needs a required_documents list of nonblank names.",
        )

        evidence: list[Evidence] = []
        for raw_evidence in evidence_entries:
            _require(
                isinstance(raw_evidence, dict),
                f"Case {case_id} has a malformed evidence entry.",
            )
            document = raw_evidence.get("document")
            quote = raw_evidence.get("quote")
            _require(
                isinstance(document, str) and document in corpus_texts,
                f"Case {case_id} references an unknown document: {document!r}",
            )
            _require(
                isinstance(quote, str) and quote.strip(),
                f"Case {case_id} has a blank evidence quote.",
            )
            _require(
                corpus_texts[document].count(quote) == 1,
                f"Evidence quote is not unique in {document}: "
                f"{prior._short(quote, 70)}",
            )
            _require(
                len(quote) > settings.chunk_overlap,
                f"Evidence quote must be longer than the splitter overlap: {case_id}",
            )
            _require(
                len(quote) < settings.chunk_size,
                f"Evidence quote must fit in one chunk: {case_id}",
            )
            pair = (document, quote)
            _require(
                pair not in seen_labels,
                f"Duplicate frozen evidence label in case {case_id}.",
            )
            seen_labels.add(pair)
            evidence.append(Evidence(document=document, quote=quote))

        _require(
            len(evidence) <= MAX_EVIDENCE_TARGETS,
            f"Case {case_id} has more than {MAX_EVIDENCE_TARGETS} evidence targets.",
        )
        document_names = {item.document for item in evidence}
        _require(
            len(required_documents) == len(set(required_documents)),
            f"Case {case_id} repeats a required document.",
        )
        _require(
            set(required_documents) == document_names,
            f"Case {case_id} required_documents must match the evidence documents.",
        )

        if group == "direct":
            _require(
                len(evidence) == 1,
                f"Direct case {case_id} must have exactly one evidence target.",
            )
            _require(
                len(required_documents) == 1,
                f"Direct case {case_id} must require exactly one document.",
            )
            _require(
                bool(facts),
                f"Direct case {case_id} needs at least one expected fact.",
            )
        elif group == "multi_document":
            _require(
                2 <= len(evidence) <= MAX_EVIDENCE_TARGETS,
                f"Multi-document case {case_id} needs two to four evidence targets.",
            )
            _require(
                len(document_names) == len(evidence)
                and len(document_names) >= 2,
                f"Multi-document case {case_id} must use distinct supporting documents.",
            )
            _require(
                len(required_documents) >= 2,
                f"Multi-document case {case_id} must require at least two documents.",
            )
            _require(
                bool(facts),
                f"Multi-document case {case_id} needs at least one expected fact.",
            )
        else:
            _require(
                not evidence and not required_documents and not facts,
                f"Unsupported case {case_id} must not declare evidence, documents, "
                "or expected facts.",
            )

        for fact in facts:
            _require(
                any(_norm(fact) in _norm(item.quote) for item in evidence),
                f"Expected fact is not present in any frozen evidence quote: "
                f"{case_id} / {fact!r}",
            )

        cases.append(
            Case(
                id=case_id,
                group=group,
                query=query,
                expected_facts=tuple(facts),
                rubric=rubric,
                evidence=tuple(evidence),
                required_documents=tuple(required_documents),
                note=note,
            )
        )

    direct = [case for case in cases if case.group == "direct"]
    multi = [case for case in cases if case.group == "multi_document"]
    unsupported = [case for case in cases if case.group == "unsupported"]
    _require(
        len(cases) == TOTAL_COUNT,
        f"Expected {TOTAL_COUNT} cases, found {len(cases)}.",
    )
    _require(
        len(direct) == DIRECT_COUNT,
        f"Expected {DIRECT_COUNT} direct cases, found {len(direct)}.",
    )
    _require(
        len(multi) == MULTI_COUNT,
        f"Expected {MULTI_COUNT} multi-document cases, found {len(multi)}.",
    )
    _require(
        len(unsupported) == UNSUPPORTED_COUNT,
        f"Expected {UNSUPPORTED_COUNT} unsupported cases, found {len(unsupported)}.",
    )
    return cases, dataset_sha_from_text(raw_text)


def dataset_sha_from_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _print_frozen_dataset(
    cases: list[Case], dataset_sha: str, corpus_files: dict[str, str]
) -> None:
    print("Frozen dataset (validated before indexing or model calls):")
    print(f"  dataset_sha256: {dataset_sha}")
    for name, digest in corpus_files.items():
        print(f"  corpus_sha256 {name}: {digest}")
    for case in cases:
        print(f"\n  [{case.group}] {case.id}: {case.query}")
        print(f"    required_documents: {', '.join(case.required_documents) or '(none)'}")
        print(f"    evidence_targets: {len(case.evidence)}")
        if case.expected_facts:
            for fact in case.expected_facts:
                print(f"    expected_fact: {fact}")
        else:
            print("    expected_facts: none (abstention required)")
        print(f"    rubric: {case.rubric}")


# ---------------------------------------------------------------------------
# Indexing and label resolution
# ---------------------------------------------------------------------------


def _resolve_evidence(
    cases: list[Case],
    summaries: dict[str, ingest.DocumentSummary],
    stored_chunks: list[frozen.StoredChunk],
) -> dict[str, tuple[ResolvedEvidence, ...]]:
    by_filename = {summary.filename: summary for summary in summaries.values()}
    resolved: dict[str, tuple[ResolvedEvidence, ...]] = {}
    print("\nResolved frozen evidence labels:")
    for case in cases:
        if not case.evidence:
            print(f"  {case.id}: no evidence targets (unsupported case)")
            resolved[case.id] = ()
            continue
        items: list[ResolvedEvidence] = []
        for evidence in case.evidence:
            summary = by_filename.get(evidence.document)
            _require(summary is not None, f"Evidence document missing: {evidence.document}")
            matches = [
                chunk
                for chunk in stored_chunks
                if chunk.document_id == summary.document_id
                and evidence.quote in chunk.text
            ]
            _require(
                len(matches) == 1,
                f"Expected exactly one stored chunk for {case.id} in "
                f"{evidence.document}, found {len(matches)}.",
            )
            items.append(
                ResolvedEvidence(
                    evidence=evidence,
                    document_id=summary.document_id,
                    chunk_id=matches[0].chunk_id,
                )
            )
            print(
                f"  {case.id}: {evidence.document} -> "
                f"document_id={summary.document_id} chunk_id={matches[0].chunk_id}"
            )
        _require(
            len({item.chunk_id for item in items}) == len(items),
            f"Case {case.id} evidence labels must resolve to distinct chunks.",
        )
        _require(
            len({item.document_id for item in items}) == len(items),
            f"Case {case.id} evidence labels must resolve to distinct documents.",
        )
        _require(
            {item.evidence.document for item in items}
            == set(case.required_documents),
            f"Case {case.id} required document mapping is inconsistent.",
        )
        resolved[case.id] = tuple(items)
    return resolved


# ---------------------------------------------------------------------------
# Live execution
# ---------------------------------------------------------------------------


def _execute_cases(
    cases: list[Case],
    resolved: dict[str, tuple[ResolvedEvidence, ...]],
    settings: ingest.Settings,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    print("\nExecuting exactly one POST /ask per case against the shared corpus index:")
    with TestClient(app_main.app) as client:
        for case in cases:
            result = CaseResult(case=case, resolved=resolved[case.id])
            retriever = prior.TimedRetriever(ingest.DocumentRetriever(settings))
            chat = prior.TimedChat(
                ChatOllama(
                    model=ANSWER_MODEL,
                    base_url=OLLAMA_BASE_URL,
                    temperature=0,
                    format="json",
                )
            )
            service = AnswerService(settings, retriever=retriever, chat_model=chat)
            app_main.app.dependency_overrides[app_main.get_answerer] = (
                lambda: service
            )
            started = time.perf_counter()
            try:
                response = client.post("/ask", json={"question": case.query})
                result.status = response.status_code
                result.response_text = response.text
                try:
                    parsed = response.json()
                    result.body = parsed if isinstance(parsed, dict) else None
                except Exception:
                    result.body = None
            except Exception as exc:
                result.exception = f"{type(exc).__name__}: {exc}"
            finally:
                result.total_ms = (time.perf_counter() - started) * 1000.0
                app_main.app.dependency_overrides.pop(app_main.get_answerer, None)

            result.hits = list(retriever.hits)
            result.retrieval_ms = retriever.elapsed_ms
            result.retrieval_calls = retriever.calls
            result.retrieval_error = retriever.error
            result.generation_calls = chat.calls
            result.generation_ms = chat.elapsed_ms if chat.calls else 0.0
            result.generation_error = chat.error
            result.token_counts = dict(chat.token_counts)

            if result.status == 200:
                result.validation_errors = prior._validate_response(
                    object(), result.hits, result.body
                )
            _assess(result)
            _print_case_line(result)
            results.append(result)
    return results


def _candidate_relation(
    hit: ingest.SearchHit, result: CaseResult
) -> str:
    expected_ids = {item.chunk_id for item in result.resolved}
    expected_documents = {item.document_id for item in result.resolved}
    if hit.chunk_id in expected_ids:
        return "expected_evidence_chunk"
    if hit.document_id in expected_documents:
        return "same_document_alternative_not_frozen_evidence"
    if result.case.group == "unsupported":
        return "corpus_candidate_no_frozen_support"
    return "other_corpus_document"


def _assess(result: CaseResult) -> None:
    body = result.body if isinstance(result.body, dict) else {}
    hits = result.hits
    expected_ids = {item.chunk_id for item in result.resolved}
    required_doc_ids = {
        item.document_id
        for item in result.resolved
        if item.evidence.document in result.case.required_documents
    }
    hit_ids = {hit.chunk_id for hit in hits}
    hit_doc_ids = {hit.document_id for hit in hits}
    matched = expected_ids & hit_ids
    recall = len(matched) / len(expected_ids) if expected_ids else None
    coverage = (
        len(required_doc_ids & hit_doc_ids) / len(required_doc_ids)
        if required_doc_ids
        else None
    )

    abstained = body.get("abstained") is True
    answered = body.get("abstained") is False
    answer = body.get("answer") if isinstance(body.get("answer"), str) else ""
    raw_sources = body.get("sources") if isinstance(body.get("sources"), list) else []
    sources = [source for source in raw_sources if isinstance(source, dict)]
    selected_ids = [
        source.get("chunk_id")
        for source in sources
        if isinstance(source.get("chunk_id"), str)
    ]
    selected_set = set(selected_ids)
    hit_by_id = {hit.chunk_id: hit for hit in hits}
    selected_doc_ids = {
        hit_by_id[chunk_id].document_id
        for chunk_id in selected_set
        if chunk_id in hit_by_id
    }

    fact_checks = [
        {"fact": fact, "present": _norm(fact) in _norm(answer)}
        for fact in result.case.expected_facts
    ]
    present_facts = sum(1 for check in fact_checks if check["present"])
    total_facts = len(fact_checks)

    operational = result.exception is not None or result.status != 200
    validation_failed = bool(result.validation_errors)

    if operational:
        provenance = (
            "SKIPPED: request returned no usable 200 response"
            if result.exception is None
            else "SKIPPED: request raised before a response"
        )
    elif validation_failed:
        provenance = "FAIL: " + "; ".join(result.validation_errors)
    else:
        provenance = (
            "PASS: every citation matched an exact candidate by chunk_id, "
            "document_id, filename, page, and exact quote substring"
        )

    if result.case.group == "unsupported":
        if operational:
            factual = "not_assessable"
            relevance = "not_assessable: no usable response"
            attribution = "operational_error"
        elif validation_failed:
            factual = "not_assessable"
            relevance = "not_assessable: response contract defect"
            attribution = "provenance_validation_defect"
        elif abstained and not sources and answer == ABSTAIN_ANSWER:
            factual = "correct_abstention"
            relevance = "correct no-support behavior"
            attribution = "none"
        elif abstained:
            factual = "abstained_with_defect"
            relevance = "abstained but response shape was not the clean fixed abstention"
            attribution = "abstention_shape_defect"
        else:
            factual = "incorrect_false_grounding"
            relevance = (
                "answered an unsupported question from retrieved corpus candidates"
            )
            attribution = "answered_unsupported_question"
    else:
        evidence_complete = bool(expected_ids) and expected_ids <= hit_ids
        if operational:
            factual = "not_assessable"
            relevance = "not_assessable: no usable response"
            attribution = "operational_error"
        elif validation_failed:
            factual = "not_assessable"
            relevance = "not_assessable: response contract defect"
            attribution = "provenance_validation_defect"
        elif abstained:
            factual = "abstained"
            relevance = "abstained without claims"
            attribution = (
                "false_abstention_despite_sufficient_evidence"
                if evidence_complete
                else "abstention_with_retrieval_evidence_miss"
            )
        elif answered:
            if total_facts and present_facts == total_facts:
                factual = "correct"
                attribution = "none"
            elif present_facts:
                factual = "partial"
                attribution = (
                    "generation_incomplete_despite_sufficient_evidence"
                    if evidence_complete
                    else "partial_with_retrieval_evidence_miss"
                )
            else:
                factual = "incorrect_or_unsupported"
                attribution = (
                    "generation_failed_despite_sufficient_evidence"
                    if evidence_complete
                    else "incorrect_with_retrieval_evidence_miss"
                )
            if expected_ids & selected_set:
                relevance = "cited at least one expected evidence chunk"
            elif required_doc_ids & selected_doc_ids:
                relevance = "cited a same-document alternative, not the labeled chunk"
            else:
                relevance = "cited only other corpus documents"
        else:
            factual = "not_assessable"
            relevance = "not_assessable: no boolean abstained flag"
            attribution = "response_shape_defect"

    evidence_complete = (
        bool(expected_ids) and expected_ids <= hit_ids
        if result.case.group != "unsupported"
        else None
    )
    false_abstention = bool(
        result.case.group != "unsupported"
        and abstained
        and evidence_complete
        and not operational
        and not validation_failed
    )
    retrieval_evidence_miss = bool(
        result.case.group != "unsupported" and not evidence_complete
    )
    failed_with_sufficient_retrieval = bool(
        result.case.group != "unsupported"
        and evidence_complete
        and not operational
        and not validation_failed
        and factual != "correct"
    )
    citation_complete = bool(expected_ids) and expected_ids <= selected_set
    citation_expected = len(expected_ids & selected_set)
    citation_total = len(selected_ids)

    result.assessment = {
        "abstained": abstained,
        "answered": answered,
        "answer": answer,
        "provenance": provenance,
        "validation_errors": list(result.validation_errors),
        "recall_at_4": recall,
        "evidence_complete": evidence_complete,
        "matched_expected_chunk_ids": sorted(matched),
        "missing_expected_chunk_ids": sorted(expected_ids - hit_ids),
        "required_document_ids": sorted(required_doc_ids),
        "covered_document_ids": sorted(required_doc_ids & hit_doc_ids),
        "document_coverage": coverage,
        "complete_document_coverage": (
            coverage == 1.0 if coverage is not None else None
        ),
        "fact_checks": fact_checks,
        "facts_present": present_facts,
        "facts_total": total_facts,
        "factual_correctness": factual,
        "relevance": relevance,
        "grounding": (
            "mechanically grounded in verified candidate quotes"
            if provenance.startswith("PASS")
            else "grounding not established: " + provenance.split(":", 1)[0]
        ),
        "attribution": attribution,
        "citation_chunk_ids": selected_ids,
        "citation_expected_chunks": citation_expected,
        "citation_total_chunks": citation_total,
        "citation_complete": citation_complete,
        "false_abstention": false_abstention,
        "retrieval_evidence_miss": retrieval_evidence_miss,
        "failed_with_sufficient_retrieval": failed_with_sufficient_retrieval,
    }

    flags: list[str] = []
    if operational:
        flags.append("operational error: no usable 200 response")
    if validation_failed:
        flags.append("response provenance/contract validation failed")
    if result.case.group == "unsupported":
        if factual == "incorrect_false_grounding":
            flags.append(
                "unsupported question answered without support; inspect cited quote "
                "for adjacent-but-non-answering text"
            )
        elif factual == "abstained_with_defect":
            flags.append("abstained but not with the clean fixed abstention shape")
    else:
        if false_abstention:
            flags.append("false abstention although all labeled evidence was retrieved")
        if retrieval_evidence_miss:
            flags.append("retrieval evidence miss: not all expected chunks in top four")
            if coverage == 1.0:
                flags.append(
                    "required document is still covered by a same-document alternative; "
                    "coverage is not the same as labeled-evidence support"
                )
        if factual == "partial":
            flags.append("partial factual coverage; inspect missing expected facts")
        if factual == "incorrect_or_unsupported":
            flags.append("no expected fact found in the returned answer")
        if answered and not citation_complete:
            flags.append(
                "answered without citing every expected evidence chunk; inspect "
                "alternative or other-document citations"
            )
    result.review_flags = flags


def _print_case_line(result: CaseResult) -> None:
    assessment = result.assessment
    body = result.body if isinstance(result.body, dict) else {}
    generation = (
        f"{result.generation_ms:.0f} ms"
        if result.generation_calls
        else "skipped (no chat invocation)"
    )
    print(
        f"  {result.case.id} [{result.case.group}] http={result.status!r} "
        f"abstained={body.get('abstained')!r} "
        f"recall@4={_fmt(assessment.get('recall_at_4'))} "
        f"evidence_complete={assessment.get('evidence_complete')} "
        f"doc_coverage={_fmt(assessment.get('document_coverage'))} "
        f"facts={assessment.get('facts_present')}/{assessment.get('facts_total')} "
        f"factual={assessment.get('factual_correctness')} "
        f"provenance={'PASS' if str(assessment.get('provenance')).startswith('PASS') else 'CHECK'} "
        f"retrieval={result.retrieval_ms:.0f} ms generation={generation} "
        f"total={result.total_ms:.0f} ms"
    )
    if result.review_flags:
        for flag in result.review_flags:
            print(f"    review_flag: {flag}")


# ---------------------------------------------------------------------------
# Metrics and reporting
# ---------------------------------------------------------------------------


def _correctness_counts(results: list[CaseResult]) -> dict[str, int]:
    counts = {value: 0 for value in FACTUAL_VALUES}
    counts["correct_abstention"] = 0
    counts["abstained_with_defect"] = 0
    counts["incorrect_false_grounding"] = 0
    for result in results:
        value = result.assessment["factual_correctness"]
        counts[value] = counts.get(value, 0) + 1
    return counts


def _latency(values: list[float]) -> float | None:
    return _mean(values)


def _aggregate(results: list[CaseResult]) -> dict[str, Any]:
    direct = [r for r in results if r.case.group == "direct"]
    multi = [r for r in results if r.case.group == "multi_document"]
    unsupported = [r for r in results if r.case.group == "unsupported"]
    answerable = direct + multi

    def recalls(items: list[CaseResult]) -> list[float]:
        return [
            float(r.assessment["recall_at_4"])
            for r in items
            if r.assessment["recall_at_4"] is not None
        ]

    answered_answerable = [
        r for r in answerable if r.assessment["answered"]
    ]
    citation_denominator = len(answered_answerable)
    citation_complete_cases = sum(
        1 for r in answered_answerable if r.assessment["citation_complete"]
    )
    expected_cited = sum(
        r.assessment["citation_expected_chunks"] for r in answered_answerable
    )
    expected_available = sum(
        len({item.chunk_id for item in r.resolved}) for r in answered_answerable
    )
    cited_total = sum(
        r.assessment["citation_total_chunks"] for r in answered_answerable
    )

    operational = [
        r.case.id for r in results if r.exception or r.status != 200
    ]
    validation_defects = [
        r.case.id for r in results if r.validation_errors
    ]
    false_abstentions = [
        r.case.id for r in answerable if r.assessment["false_abstention"]
    ]
    retrieval_misses = [
        r.case.id for r in answerable if r.assessment["retrieval_evidence_miss"]
    ]
    failed_with_sufficient = [
        r.case.id
        for r in answerable
        if r.assessment["failed_with_sufficient_retrieval"]
    ]

    generation_latencies = [
        r.generation_ms for r in results if r.generation_calls
    ]
    token_sums: dict[str, int] = {}
    token_case_counts: dict[str, int] = {}
    for result in results:
        for key, value in result.token_counts.items():
            token_sums[key] = token_sums.get(key, 0) + value
            token_case_counts[key] = token_case_counts.get(key, 0) + 1

    multi_coverage = [
        float(r.assessment["document_coverage"])
        for r in multi
        if r.assessment["document_coverage"] is not None
    ]
    multi_complete = sum(
        1 for r in multi if r.assessment["complete_document_coverage"]
    )

    return {
        "total_cases": len(results),
        "direct_cases": len(direct),
        "multi_document_cases": len(multi),
        "unsupported_cases": len(unsupported),
        "answerable_cases": len(answerable),
        "mean_recall_at_4_all_answerable": _mean(recalls(answerable)),
        "mean_recall_at_4_direct": _mean(recalls(direct)),
        "mean_recall_at_4_multi_document": _mean(recalls(multi)),
        "per_case_recall_at_4": {
            r.case.id: r.assessment["recall_at_4"] for r in answerable
        },
        "evidence_complete_cases": sum(
            1 for r in answerable if r.assessment["evidence_complete"]
        ),
        "retrieval_evidence_misses": retrieval_misses,
        "multi_document_mean_document_coverage": _mean(multi_coverage),
        "multi_document_complete_coverage_count": multi_complete,
        "multi_document_complete_coverage_denominator": len(multi),
        "multi_document_per_case_document_coverage": {
            r.case.id: r.assessment["document_coverage"] for r in multi
        },
        "answer_correctness_counts": {
            "direct": _correctness_counts(direct),
            "multi_document": _correctness_counts(multi),
            "answerable_overall": _correctness_counts(answerable),
        },
        "unsupported_correctness_counts": _correctness_counts(unsupported),
        "correct_abstention_rate": (
            sum(
                1
                for r in unsupported
                if r.assessment["factual_correctness"] == "correct_abstention"
            )
            / len(unsupported)
            if unsupported
            else None
        ),
        "false_abstentions": false_abstentions,
        "failed_responses_with_sufficient_retrieval": failed_with_sufficient,
        "citation_denominator_answered_answerable": citation_denominator,
        "citation_complete_cases": citation_complete_cases,
        "citation_complete_case_rate": (
            citation_complete_cases / citation_denominator
            if citation_denominator
            else None
        ),
        "citation_expected_chunk_coverage": (
            expected_cited / expected_available if expected_available else None
        ),
        "citation_precision_on_answered_answerable": (
            expected_cited / cited_total if cited_total else None
        ),
        "citation_expected_chunks_cited": expected_cited,
        "citation_expected_chunks_available": expected_available,
        "citation_chunks_total": cited_total,
        "operational_errors": operational,
        "validation_defects": validation_defects,
        "mean_retrieval_ms": _latency(
            [r.retrieval_ms for r in results if r.retrieval_calls]
        ),
        "mean_generation_ms": _latency(generation_latencies),
        "mean_total_ask_ms": _latency([r.total_ms for r in results]),
        "generation_skipped_cases": [
            r.case.id for r in results if r.generation_calls == 0
        ],
        "token_sums": token_sums,
        "token_case_counts": token_case_counts,
        "complete_baseline": (
            len(results) == TOTAL_COUNT
            and not operational
            and not validation_defects
        ),
    }


def _case_payload(result: CaseResult) -> dict[str, Any]:
    assessment = result.assessment
    body = result.body if isinstance(result.body, dict) else {}
    return {
        "id": result.case.id,
        "group": result.case.group,
        "query": result.case.query,
        "rubric": result.case.rubric,
        "note": result.case.note,
        "expected_facts": list(result.case.expected_facts),
        "required_documents": list(result.case.required_documents),
        "expected_evidence": [
            {
                "document": item.evidence.document,
                "document_id": item.document_id,
                "chunk_id": item.chunk_id,
                "quote": item.evidence.quote,
            }
            for item in result.resolved
        ],
        "http_status": result.status,
        "request_exception": result.exception,
        "response_body": body,
        "response_text_if_unparsed": (
            result.response_text if result.body is None else None
        ),
        "retrieval": {
            "hits": [
                {
                    "rank": rank,
                    "chunk_id": hit.chunk_id,
                    "document_id": hit.document_id,
                    "filename": hit.filename,
                    "page": hit.page,
                    "relation": _candidate_relation(hit, result),
                    "excerpt": hit.excerpt,
                }
                for rank, hit in enumerate(result.hits, start=1)
            ],
            "calls": result.retrieval_calls,
            "wall_ms": result.retrieval_ms,
            "error": result.retrieval_error,
        },
        "generation": {
            "calls": result.generation_calls,
            "wall_ms": result.generation_ms if result.generation_calls else None,
            "skipped": result.generation_calls == 0,
            "error": result.generation_error,
            "token_counts": result.token_counts,
        },
        "total_ask_wall_ms": result.total_ms,
        "citations": [
            {
                "index": index,
                "chunk_id": source.get("chunk_id"),
                "document_id": source.get("document_id"),
                "filename": source.get("filename"),
                "page": source.get("page"),
                "quote": source.get("quote"),
                "is_expected_evidence_chunk": (
                    source.get("chunk_id")
                    in {item.chunk_id for item in result.resolved}
                ),
            }
            for index, source in enumerate(
                body.get("sources", [])
                if isinstance(body.get("sources"), list)
                else []
            )
            if isinstance(source, dict)
        ],
        "assessment": assessment,
        "automated_review_flags": result.review_flags,
    }


def _report_markdown(
    payload: dict[str, Any], results: list[CaseResult]
) -> str:
    run = payload["run"]
    metrics = payload["metrics"]
    lines: list[str] = []
    lines.append("# Atlas AI Milestone 4 Task A answer-quality report")
    lines.append("")
    lines.append(f"- Run directory: `{run['run_dir']}`")
    lines.append(f"- Dataset: `{run['dataset_path']}`")
    lines.append(f"- Dataset SHA-256: `{run['dataset_sha256']}`")
    lines.append(f"- Corpus aggregate SHA-256: `{run['corpus_aggregate_sha256']}`")
    lines.append(f"- Embedding model: `{run['embedding_model']}`")
    lines.append(f"- Answer model: `{run['answer_model']}`")
    lines.append(f"- Ollama base URL: `{run['ollama_base_url']}`")
    lines.append(
        f"- Chunking: size={run['chunk_size']}, overlap={run['chunk_overlap']}"
    )
    lines.append(f"- Corpus chunks: {run['corpus_chunks']}")
    lines.append(f"- Corpus indexing time: {run['indexing_seconds']:.2f} s")
    lines.append("- Endpoint: real in-process `POST /ask` via FastAPI TestClient")
    lines.append("- Dependency override: `main.get_answerer` only")
    lines.append("- Answer verification, prompt, and abstention logic: production")
    lines.append("- Requests: exactly one per case (20 total)")
    lines.append("")
    lines.append("## Corpus fingerprints")
    lines.append("")
    for name, digest in run["corpus_files"].items():
        lines.append(f"- `{name}`: `{digest}`")
    lines.append("")

    lines.append("## Metrics")
    lines.append("")
    lines.append(
        f"- Mean Recall@4 (macro over 15 answerable): "
        f"**{_fmt(metrics['mean_recall_at_4_all_answerable'], 3)}**"
    )
    lines.append(
        f"- Mean Recall@4 direct: {_fmt(metrics['mean_recall_at_4_direct'], 3)}; "
        f"multi-document: {_fmt(metrics['mean_recall_at_4_multi_document'], 3)}"
    )
    lines.append(
        f"- Evidence-complete cases: {metrics['evidence_complete_cases']} / 15; "
        f"retrieval evidence misses: "
        f"{', '.join(metrics['retrieval_evidence_misses']) or 'none'}"
    )
    lines.append(
        f"- Multi-document distinct document coverage: "
        f"{metrics['multi_document_complete_coverage_count']} / "
        f"{metrics['multi_document_complete_coverage_denominator']} complete; "
        f"mean coverage {_fmt(metrics['multi_document_mean_document_coverage'], 3)}"
    )
    lines.append(
        f"- Correct abstention rate (5 unsupported): "
        f"**{_fmt(metrics['correct_abstention_rate'], 3)}**"
    )
    lines.append(
        "- Answer correctness (answerable): "
        + json.dumps(metrics["answer_correctness_counts"]["answerable_overall"])
    )
    lines.append(
        "- Answer correctness (direct): "
        + json.dumps(metrics["answer_correctness_counts"]["direct"])
    )
    lines.append(
        "- Answer correctness (multi-document): "
        + json.dumps(metrics["answer_correctness_counts"]["multi_document"])
    )
    lines.append(
        "- Unsupported outcomes: "
        + json.dumps(metrics["unsupported_correctness_counts"])
    )
    lines.append(
        f"- Citation denominator (answered answerable responses): "
        f"{metrics['citation_denominator_answered_answerable']}; complete expected-"
        f"chunk citations: {metrics['citation_complete_cases']} "
        f"({_fmt(metrics['citation_complete_case_rate'], 3)}); expected-chunk "
        f"citation coverage {_fmt(metrics['citation_expected_chunk_coverage'], 3)} "
        f"({metrics['citation_expected_chunks_cited']} / "
        f"{metrics['citation_expected_chunks_available']}); citation precision "
        f"{_fmt(metrics['citation_precision_on_answered_answerable'], 3)} "
        f"({metrics['citation_expected_chunks_cited']} / "
        f"{metrics['citation_chunks_total']} citations)"
    )
    lines.append(
        f"- False abstentions: "
        f"{', '.join(metrics['false_abstentions']) or 'none'}"
    )
    lines.append(
        f"- Failed responses despite sufficient retrieved evidence: "
        f"{', '.join(metrics['failed_responses_with_sufficient_retrieval']) or 'none'}"
    )
    lines.append(
        f"- Operational errors: "
        f"{', '.join(metrics['operational_errors']) or 'none'}"
    )
    lines.append(
        f"- Response validation defects: "
        f"{', '.join(metrics['validation_defects']) or 'none'}"
    )
    lines.append(
        f"- Mean retrieval / generation / total latency: "
        f"{_fmt(metrics['mean_retrieval_ms'], 0)} / "
        f"{_fmt(metrics['mean_generation_ms'], 0)} / "
        f"{_fmt(metrics['mean_total_ask_ms'], 0)} ms"
    )
    lines.append(
        "- Generation skipped: "
        f"{', '.join(metrics['generation_skipped_cases']) or 'none'}"
    )
    if metrics["token_sums"]:
        lines.append(
            "- Token totals where surfaced: "
            + ", ".join(
                f"{key}={value} (n={metrics['token_case_counts'][key]})"
                for key, value in metrics["token_sums"].items()
            )
        )
    else:
        lines.append("- Token totals: unavailable in local response metadata")
    lines.append(
        f"- Verdict: **{'VALID COMPLETE BASELINE' if metrics['complete_baseline'] else 'INCOMPLETE / FAILED RUN'}**"
    )
    lines.append("")

    lines.append("## Automated per-case results")
    lines.append("")
    for result in results:
        payload_case = _case_payload(result)
        assessment = payload_case["assessment"]
        lines.append(
            f"### {payload_case['id']} [{payload_case['group']}] "
            f"{'PASS' if assessment['factual_correctness'] in {'correct', 'correct_abstention'} else 'CHECK'}"
        )
        lines.append("")
        lines.append(f"- Query: {payload_case['query']}")
        lines.append(f"- Rubric: {payload_case['rubric']}")
        lines.append(f"- Expected facts: {json.dumps(payload_case['expected_facts'])}")
        lines.append(
            "- Expected evidence chunks: "
            + (
                ", ".join(
                    f"`{item['chunk_id']}` ({item['document']})"
                    for item in payload_case["expected_evidence"]
                )
                or "(none; abstention required)"
            )
        )
        lines.append(
            f"- HTTP status: {payload_case['http_status']!r}; "
            f"abstained: {assessment['abstained']!r}; "
            f"answered: {assessment['answered']!r}"
        )
        lines.append(
            f"- Recall@4: {_fmt(assessment['recall_at_4'])}; "
            f"evidence complete: {assessment['evidence_complete']}; "
            f"missing expected chunks: "
            f"{', '.join(assessment['missing_expected_chunk_ids']) or 'none'}"
        )
        lines.append(
            f"- Document coverage: {_fmt(assessment['document_coverage'])}; "
            f"complete: {assessment['complete_document_coverage']}"
        )
        lines.append(
            f"- Timing: retrieval {result.retrieval_ms:.0f} ms "
            f"({result.retrieval_calls} call(s)); generation "
            + (
                f"{result.generation_ms:.0f} ms ({result.generation_calls} call(s))"
                if result.generation_calls
                else "skipped (0 calls)"
            )
            + f"; total /ask {result.total_ms:.0f} ms"
        )
        lines.append(
            "- Tokens: "
            + (
                json.dumps(result.token_counts)
                if result.token_counts
                else "unavailable in local response metadata"
            )
        )
        lines.append(f"- Provenance: {assessment['provenance']}")
        if assessment["validation_errors"]:
            for error in assessment["validation_errors"]:
                lines.append(f"  - validation error: {error}")
        lines.append(
            "- Fact checks: "
            + "; ".join(
                f"{'PRESENT' if check['present'] else 'MISSING'}: {check['fact']}"
                for check in assessment["fact_checks"]
            )
            if assessment["fact_checks"]
            else "- Fact checks: not applicable (unsupported case)"
        )
        lines.append(
            f"- Factual correctness: **{assessment['factual_correctness']}**; "
            f"relevance: {assessment['relevance']}; "
            f"grounding: {assessment['grounding']}; "
            f"attribution: {assessment['attribution']}"
        )
        lines.append(
            f"- Citation check: complete={assessment['citation_complete']}; "
            f"expected chunks cited={assessment['citation_expected_chunks']}; "
            f"total citations={assessment['citation_total_chunks']}"
        )
        lines.append("")
        lines.append("Candidates passed to AnswerService:")
        if payload_case["retrieval"]["hits"]:
            for hit in payload_case["retrieval"]["hits"]:
                page = "none" if hit["page"] is None else str(hit["page"])
                lines.append(
                    f"- rank {hit['rank']}: `{hit['chunk_id']}` "
                    f"[{hit['filename']} page={page}] relation={hit['relation']}"
                )
                lines.append(f"  - excerpt: \"{prior._short(hit['excerpt'], 220)}\"")
        else:
            lines.append("- (none)")
        lines.append("")
        lines.append("Returned answer (verbatim):")
        if payload_case["response_body"] and isinstance(
            payload_case["response_body"].get("answer"), str
        ):
            lines.append("```")
            lines.append(payload_case["response_body"]["answer"])
            lines.append("```")
        else:
            lines.append("(no parsed answer)")
        lines.append("")
        lines.append("Citations (verbatim):")
        if payload_case["citations"]:
            for citation in payload_case["citations"]:
                lines.append(
                    f"- `{citation['chunk_id']}` [{citation['filename']}] "
                    f"expected={citation['is_expected_evidence_chunk']}"
                )
                lines.append(f"  - quote: \"{prior._short(citation['quote'] or '', 300)}\"")
        else:
            lines.append("- (none)")
        lines.append("")
        lines.append(
            "Automated review flags: "
            + ("; ".join(payload_case["automated_review_flags"]) or "none")
        )
        lines.append("")
        lines.append(f"Case note: {payload_case['note']}")
        lines.append("")

    lines.append("## Manual review (separate from automated classification)")
    lines.append("")
    lines.append(
        "Automated metrics above are unchanged by review. Manual checks against "
        "the actual answer, candidates, and citations should be recorded here "
        "after the run. Review may note alternative genuinely supporting "
        "passages, ambiguous extractions, or false-positive/false-negative "
        "automated labels without silently rewriting the metrics."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Text-containment fact checks are conservative; a correct answer using "
        "a different but genuinely supporting passage can be marked partial or "
        "incorrect and requires manual review."
    )
    lines.append(
        "- Citation/provenance checks establish only that quotes exist in exact "
        "retrieved candidates; they do not establish relevance, sufficiency, or "
        "factual correctness."
    )
    lines.append(
        "- One synthetic four-document corpus and one local model configuration; "
        "results are not a general benchmark and are not tuned after observing "
        "scores."
    )
    lines.append(
        "- Latencies and token counts are descriptive local measurements, "
        "including cold-cache/model-load variation."
    )
    lines.append("")
    return "\n".join(lines)


def _run() -> int:
    run_dir = frozen._fresh_run_dir()
    settings = ingest.Settings(
        data_dir=run_dir / "corpus",
        embedding_model=EMBEDDING_MODEL,
        ollama_base_url=OLLAMA_BASE_URL,
    )

    print("Atlas AI Milestone 4 Task A answer-quality evaluation")
    print(f"  embedding_model: {EMBEDDING_MODEL}")
    print(f"  answer_model: {ANSWER_MODEL}")
    print(f"  ollama_base_url: {OLLAMA_BASE_URL}")
    print(f"  chunk_size: {settings.chunk_size}, overlap: {settings.chunk_overlap}")
    print(f"  isolated_run_dir: {run_dir}")
    print("  main application store is not used; no index is deleted.")

    dataset_sha, corpus_files, corpus_aggregate = _fingerprints()
    corpus_texts = frozen._load_corpus()
    cases, dataset_sha_loaded = _load_cases(corpus_texts, settings)
    _require(
        dataset_sha == dataset_sha_loaded,
        "Dataset fingerprint changed between hashing and validation.",
    )
    _print_frozen_dataset(cases, dataset_sha, corpus_files)

    summaries, total_chunks, indexing_seconds = frozen._ingest_corpus(
        settings, corpus_texts
    )
    stored_chunks = frozen._read_stored_chunks(settings)
    resolved = _resolve_evidence(cases, summaries, stored_chunks)
    results = _execute_cases(cases, resolved, settings)

    metrics = _aggregate(results)
    run_info = {
        "run_dir": str(run_dir),
        "dataset_path": str(DATASET_PATH),
        "dataset_sha256": dataset_sha,
        "corpus_aggregate_sha256": corpus_aggregate,
        "corpus_files": corpus_files,
        "embedding_model": EMBEDDING_MODEL,
        "answer_model": ANSWER_MODEL,
        "ollama_base_url": OLLAMA_BASE_URL,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "corpus_chunks": total_chunks,
        "indexing_seconds": indexing_seconds,
        "endpoint": "in-process POST /ask via FastAPI TestClient",
        "dependency_override": "main.get_answerer only",
        "requests_sent": len(results),
        "production_prompt_and_verification": True,
        "isolation": "fresh git-ignored local-data/evaluation run directory",
    }
    payload = {
        "run": run_info,
        "metrics": metrics,
        "cases": [_case_payload(result) for result in results],
        "manual_review": {
            "status": "pending manual review after automated run",
            "note": (
                "Automated classification is not changed by review. Any "
                "adjustment must be stated separately with the case id, actual "
                "answer/citation evidence, and reason."
            ),
        },
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "quality_results.json"
    report_path = run_dir / "quality_report.md"
    results_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path.write_text(
        _report_markdown(payload, results), encoding="utf-8"
    )

    print("\nMetrics:")
    print(
        f"  mean_recall_at_4 (15 answerable): "
        f"{_fmt(metrics['mean_recall_at_4_all_answerable'], 3)}"
    )
    print(
        f"  direct={_fmt(metrics['mean_recall_at_4_direct'], 3)} "
        f"multi_document={_fmt(metrics['mean_recall_at_4_multi_document'], 3)}"
    )
    print(
        f"  evidence_complete: {metrics['evidence_complete_cases']}/15; "
        f"retrieval_misses: "
        f"{', '.join(metrics['retrieval_evidence_misses']) or 'none'}"
    )
    print(
        f"  multi_document_complete_coverage: "
        f"{metrics['multi_document_complete_coverage_count']}/5; "
        f"mean_document_coverage="
        f"{_fmt(metrics['multi_document_mean_document_coverage'], 3)}"
    )
    print(
        f"  correct_abstention_rate (5 unsupported): "
        f"{_fmt(metrics['correct_abstention_rate'], 3)}"
    )
    print(
        f"  answerable_correctness: "
        f"{json.dumps(metrics['answer_correctness_counts']['answerable_overall'])}"
    )
    print(
        f"  citation_denominator: "
        f"{metrics['citation_denominator_answered_answerable']}; "
        f"complete_case_rate={_fmt(metrics['citation_complete_case_rate'], 3)}; "
        f"expected_chunk_coverage="
        f"{_fmt(metrics['citation_expected_chunk_coverage'], 3)}; "
        f"precision={_fmt(metrics['citation_precision_on_answered_answerable'], 3)}"
    )
    print(
        f"  false_abstentions: "
        f"{', '.join(metrics['false_abstentions']) or 'none'}"
    )
    print(
        f"  failed_with_sufficient_retrieval: "
        f"{', '.join(metrics['failed_responses_with_sufficient_retrieval']) or 'none'}"
    )
    print(
        f"  operational_errors: "
        f"{', '.join(metrics['operational_errors']) or 'none'}"
    )
    print(
        f"  validation_defects: "
        f"{', '.join(metrics['validation_defects']) or 'none'}"
    )
    print(
        f"  mean_retrieval_ms={_fmt(metrics['mean_retrieval_ms'], 0)} "
        f"mean_generation_ms={_fmt(metrics['mean_generation_ms'], 0)} "
        f"mean_total_ask_ms={_fmt(metrics['mean_total_ask_ms'], 0)}"
    )
    print(
        f"  generation_skipped: "
        f"{', '.join(metrics['generation_skipped_cases']) or 'none'}"
    )
    print(
        "  tokens: "
        + (
            ", ".join(
                f"{key}={value} (n={metrics['token_case_counts'][key]})"
                for key, value in metrics["token_sums"].items()
            )
            or "unavailable in local response metadata"
        )
    )
    print(f"\n  results_json: {results_path}")
    print(f"  report_markdown: {report_path}")

    if len(results) != TOTAL_COUNT:
        print(
            f"\nRESULT: INVALID RUN - expected {TOTAL_COUNT} case outcomes, "
            f"observed {len(results)}."
        )
        return 1
    if metrics["operational_errors"]:
        print(
            "\nRESULT: FAILED RUN - operational errors prevent a complete baseline. "
            "No retry was attempted."
        )
        return 1
    if metrics["validation_defects"]:
        print(
            "\nRESULT: INCOMPLETE BASELINE - response contract/provenance defects "
            "were observed; do not report this as a complete quality baseline."
        )
        return 1

    print("\nRESULT: VALID COMPLETE BASELINE")
    print(
        "Automated quality findings are reported above. Manual review remains "
        "separate from the automated classification."
    )
    return 0


def main() -> int:
    try:
        return _run()
    except EvaluationError as exc:
        print(f"\nRESULT: INVALID RUN - evaluation failure: {exc}")
        print("No quality baseline was produced.")
        return 1
    except Exception:
        print("\nRESULT: INVALID RUN - unexpected operational failure:")
        traceback.print_exc()
        print("No quality baseline was produced.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
