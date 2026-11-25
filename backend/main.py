"""FastAPI application for Atlas AI document ingestion and answering.

Exposes upload/listing, search, and extractive question answering. Indexing is
delegated to :mod:`ingest`, answering to :mod:`answer`, and every failure is
mapped to a controlled HTTP error that never leaks internal details.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from answer import AnswerResult, AnswerService
from ingest import (
    DocumentIngestor,
    DocumentRetriever,
    DocumentSummary,
    DocumentTooLargeError,
    IngestError,
    SearchHit,
    Settings,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="Atlas AI API", version="0.1.0")


def _strip_non_blank(value: str, field_name: str) -> str:
    """Strip surrounding whitespace, rejecting blank text."""
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    return stripped


class DocumentSummaryModel(BaseModel):
    """Response body describing a fully indexed document."""

    document_id: str = Field(description="Stable identifier of the document.")
    filename: str = Field(description="Original file name, display only.")
    format: str = Field(description="Detected format: pdf, markdown, or txt.")
    chunk_count: int = Field(description="Number of indexed chunks.")
    status: str = Field(description="Indexing status; always 'indexed'.")
    created_at: str = Field(description="UTC ISO-8601 indexing timestamp.")


class SearchRequest(BaseModel):
    """Search parameters; the query must contain non-whitespace text."""

    query: str = Field(description="Natural-language search query.")

    @field_validator("query")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        return _strip_non_blank(value, "Query")


class SearchHitModel(BaseModel):
    """One ranked source chunk returned by search."""

    document_id: str = Field(description="Identifier of the source document.")
    chunk_id: str = Field(description="Identifier of the matched chunk.")
    filename: str = Field(description="Original file name, display only.")
    excerpt: str = Field(description="Stored chunk text shown as the source excerpt.")
    page: int | None = Field(
        default=None, description="1-based PDF page, when the source is paginated."
    )


class AskRequest(BaseModel):
    """Question parameters; the question must contain non-whitespace text."""

    question: str = Field(description="Natural-language question.")

    @field_validator("question")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        return _strip_non_blank(value, "Question")


class AnswerSourceModel(BaseModel):
    """One verified quote with trusted retrieval metadata."""

    document_id: str = Field(description="Identifier of the source document.")
    chunk_id: str = Field(description="Identifier of the source chunk.")
    filename: str = Field(description="Original file name, display only.")
    quote: str = Field(description="Exact verbatim quote from the chunk.")
    page: int | None = Field(
        default=None, description="1-based PDF page, when the source is paginated."
    )


class AnswerResponseModel(BaseModel):
    """Extractive answer, abstention flag, and verified sources."""

    answer: str = Field(description="Answer composed only of verified quotes.")
    abstained: bool = Field(
        description="True when the documents do not contain enough evidence."
    )
    sources: list[AnswerSourceModel] = Field(
        default_factory=list, description="Verified quotes with source metadata."
    )


@lru_cache(maxsize=1)
def get_ingestor() -> DocumentIngestor:
    """Provide the process-wide ingestion service."""
    return DocumentIngestor(Settings.from_env())


@lru_cache(maxsize=1)
def get_retriever() -> DocumentRetriever:
    """Provide the process-wide retrieval service."""
    return DocumentRetriever(Settings.from_env())


@lru_cache(maxsize=1)
def get_answerer() -> AnswerService:
    """Provide the process-wide extractive answer service."""
    settings = Settings.from_env()
    return AnswerService(settings, DocumentRetriever(settings))


def _to_model(summary: DocumentSummary) -> DocumentSummaryModel:
    return DocumentSummaryModel(
        document_id=summary.document_id,
        filename=summary.filename,
        format=summary.format,
        chunk_count=summary.chunk_count,
        status=summary.status,
        created_at=summary.created_at,
    )


def _to_hit_model(hit: SearchHit) -> SearchHitModel:
    return SearchHitModel(
        document_id=hit.document_id,
        chunk_id=hit.chunk_id,
        filename=hit.filename,
        excerpt=hit.excerpt,
        page=hit.page,
    )


@app.post(
    "/documents",
    response_model=DocumentSummaryModel,
    status_code=201,
    summary="Upload and index a document",
)
async def create_document(
    file: Annotated[UploadFile, File(description="PDF, Markdown, or TXT file.")],
    ingestor: Annotated[DocumentIngestor, Depends(get_ingestor)],
) -> DocumentSummaryModel:
    """Index one upload and return its summary once fully persisted."""
    limit = ingestor.settings.max_upload_bytes
    data = await file.read(limit + 1)
    await file.close()
    if len(data) > limit:
        raise HTTPException(
            status_code=DocumentTooLargeError.status_code,
            detail=f"File exceeds the {limit} byte limit.",
        )

    try:
        summary = await run_in_threadpool(
            ingestor.ingest, filename=file.filename or "", data=data
        )
    except IngestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception:
        logger.exception("Unexpected failure while indexing a document.")
        raise HTTPException(
            status_code=500,
            detail="Document indexing failed.",
        ) from None
    return _to_model(summary)


@app.get(
    "/documents",
    response_model=list[DocumentSummaryModel],
    summary="List indexed documents",
)
def list_documents(
    ingestor: Annotated[DocumentIngestor, Depends(get_ingestor)],
) -> list[DocumentSummaryModel]:
    """Return documents that completed indexing, oldest first."""
    try:
        summaries = ingestor.list_documents()
    except IngestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception:
        logger.exception("Unexpected failure while listing documents.")
        raise HTTPException(
            status_code=500,
            detail="Indexed documents could not be read.",
        ) from None
    return [_to_model(summary) for summary in summaries]


@app.post(
    "/search",
    response_model=list[SearchHitModel],
    response_model_exclude_none=True,
    summary="Search indexed documents",
)
def search_documents(
    request: SearchRequest,
    retriever: Annotated[DocumentRetriever, Depends(get_retriever)],
) -> list[SearchHitModel]:
    """Return up to four chunks ranked against the query.

    Only committed documents are searched. Blank queries are rejected before
    any embedding call; a missing index yields an empty list without contacting
    Ollama.
    """
    try:
        hits = retriever.search(request.query)
    except IngestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception:
        logger.exception("Unexpected failure while searching documents.")
        raise HTTPException(
            status_code=500,
            detail="Document search failed.",
        ) from None
    return [_to_hit_model(hit) for hit in hits]


def _to_answer_model(result: AnswerResult) -> AnswerResponseModel:
    return AnswerResponseModel(
        answer=result.answer,
        abstained=result.abstained,
        sources=[
            AnswerSourceModel(
                document_id=source.document_id,
                chunk_id=source.chunk_id,
                filename=source.filename,
                quote=source.quote,
                page=source.page,
            )
            for source in result.sources
        ],
    )


@app.post(
    "/ask",
    response_model=AnswerResponseModel,
    response_model_exclude_none=True,
    summary="Answer a question from indexed documents",
)
def ask_question(
    request: AskRequest,
    answerer: Annotated[AnswerService, Depends(get_answerer)],
) -> AnswerResponseModel:
    """Answer extractively from up to four committed chunks.

    No evidence yields an abstention without contacting the chat model. Invalid
    model output also abstains. A missing chat model returns a controlled 503,
    and retrieval failures keep their existing status codes.
    """
    try:
        result = answerer.answer(request.question)
    except IngestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception:
        logger.exception("Unexpected failure while answering a question.")
        raise HTTPException(
            status_code=500,
            detail="Question answering failed.",
        ) from None
    return _to_answer_model(result)
