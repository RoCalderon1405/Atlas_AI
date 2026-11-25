"""Document ingestion for Atlas AI.

The module extracts text from uploaded PDF, Markdown, and TXT files, splits it
with LangChain, embeds it with an Ollama embedding model, and persists chunks
to a local persistent Chroma store. A document is exposed to callers only
after a commit marker has been written, so partially indexed content is never
listed as available.
"""

from __future__ import annotations

import io
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

logger = logging.getLogger(__name__)

DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_SEARCH_LIMIT = 4
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:0.6b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

DOCUMENTS_COLLECTION = "documents"
COMMIT_COLLECTION = "documents_committed"

DocumentFormat = Literal["pdf", "markdown", "txt"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class IngestError(Exception):
    """Base class for controlled ingestion failures.

    ``status_code`` mirrors the HTTP status the API should return, and
    ``message`` is safe to show to clients.
    """

    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnsupportedFormatError(IngestError):
    """Raised when the upload is not a PDF, Markdown, or TXT file."""

    status_code = 415


class InvalidDocumentError(IngestError):
    """Raised when a supported file is malformed or contains no text."""

    status_code = 400


class DocumentTooLargeError(IngestError):
    """Raised when the upload exceeds the configured size limit."""

    status_code = 413


class EmbeddingUnavailableError(IngestError):
    """Raised when the embedding model cannot be reached or fails."""

    status_code = 503


class StorageError(IngestError):
    """Raised when the vector store cannot be read or written."""

    status_code = 500


# ---------------------------------------------------------------------------
# Configuration and value types
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring non-numeric value for %s", name)
        return default
    return value if value > 0 else default


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for ingestion, resolved once at startup."""

    data_dir: Path = PROJECT_ROOT / "local-data"
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from environment variables with safe defaults."""
        data_dir = Path(
            os.environ.get("ATLAS_LOCAL_DATA_DIR") or PROJECT_ROOT / "local-data"
        )
        return cls(
            data_dir=data_dir,
            max_upload_bytes=_env_int(
                "ATLAS_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES
            ),
            chunk_size=_env_int("ATLAS_CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
            chunk_overlap=_env_int("ATLAS_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
            embedding_model=os.environ.get(
                "ATLAS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
            ),
            ollama_base_url=os.environ.get(
                "ATLAS_OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL
            ),
        )


@dataclass(frozen=True)
class DocumentSummary:
    """Public description of a fully indexed document."""

    document_id: str
    filename: str
    format: DocumentFormat
    chunk_count: int
    created_at: str
    status: Literal["indexed"] = "indexed"


@dataclass(frozen=True)
class SearchHit:
    """One ranked chunk of a committed document."""

    document_id: str
    chunk_id: str
    filename: str
    excerpt: str
    page: int | None = None


@dataclass(frozen=True)
class _Segment:
    """Extracted text belonging to one source location."""

    text: str
    page: int | None


@dataclass(frozen=True)
class _Chunk:
    """A split piece of a segment, numbered across the whole document."""

    index: int
    text: str
    page: int | None


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def _safe_filename(filename: str) -> str:
    """Return a display-only file name, never a filesystem path.

    Only the final path component is kept so that client-supplied names cannot
    influence storage locations.
    """
    candidate = Path(filename.replace("\\", "/")).name.strip()
    if not candidate or candidate in {".", ".."} or "\x00" in candidate:
        raise InvalidDocumentError("A valid file name is required.")
    return candidate


def _detect_format(filename: str) -> DocumentFormat:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return "pdf"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    if suffix == ".txt":
        return "txt"
    raise UnsupportedFormatError(
        "Unsupported file type. Upload a PDF, Markdown, or TXT file."
    )


def _extract_pdf(data: bytes) -> list[_Segment]:
    """Extract text per page, keeping 1-based page numbers. No OCR."""
    if not data.startswith(b"%PDF-"):
        raise InvalidDocumentError("The file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # pypdf raises several low-level error types
        raise InvalidDocumentError("The PDF is malformed or unreadable.") from exc
    if reader.is_encrypted:
        raise InvalidDocumentError("Encrypted PDFs are not supported.")

    segments: list[_Segment] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            raise InvalidDocumentError("PDF text extraction failed.") from exc
        if text.strip():
            segments.append(_Segment(text=text, page=page_number))
    if not segments:
        raise InvalidDocumentError(
            "No extractable text was found. Scanned PDFs and OCR are not supported."
        )
    return segments


def _extract_text(data: bytes) -> list[_Segment]:
    """Decode a UTF-8 Markdown or TXT file into a single segment."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidDocumentError("The file must be UTF-8 encoded text.") from exc
    if not text.strip():
        raise InvalidDocumentError("The document contains no text.")
    return [_Segment(text=text, page=None)]


def _split_segments(segments: Sequence[_Segment], settings: Settings) -> list[_Chunk]:
    """Split segments into overlapping chunks, numbering them per document."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
    )
    chunks: list[_Chunk] = []
    for segment in segments:
        for piece in splitter.split_text(segment.text):
            if piece.strip():
                chunks.append(
                    _Chunk(index=len(chunks), text=piece, page=segment.page)
                )
    if not chunks:
        raise InvalidDocumentError("The document contains no indexable text.")
    return chunks


# ---------------------------------------------------------------------------
# Chroma access
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _get_client(path: str) -> chromadb.ClientAPI:
    """Return a cached persistent Chroma client for ``path``."""
    Path(path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=path,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _default_embeddings(settings: Settings) -> Embeddings:
    return OllamaEmbeddings(
        model=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )


def chunk_id(document_id: str, index: int) -> str:
    """Build the stable Chroma identifier for one chunk."""
    return f"{document_id}:{index:05d}"


def _chunk_metadata(
    document_id: str,
    filename: str,
    document_format: DocumentFormat,
    chunk: _Chunk,
) -> dict[str, str | int]:
    """Build chunk metadata; ``page`` is present only for paginated sources."""
    metadata: dict[str, str | int] = {
        "document_id": document_id,
        "filename": filename,
        "format": document_format,
        "chunk_index": chunk.index,
    }
    if chunk.page is not None:
        metadata["page"] = chunk.page
    return metadata


# ---------------------------------------------------------------------------
# Ingestion service
# ---------------------------------------------------------------------------


class DocumentIngestor:
    """Extract, embed, and persist documents in a local Chroma store."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._embeddings = embeddings

    # -- internal helpers ---------------------------------------------------

    def _client(self) -> chromadb.ClientAPI:
        return _get_client(str(self.settings.data_dir / "chroma"))

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        embeddings = self._embeddings or _default_embeddings(self.settings)
        try:
            vectors = embeddings.embed_documents(list(texts))
        except Exception as exc:
            raise EmbeddingUnavailableError(
                "The embedding model is unavailable. Start Ollama and install "
                f"the configured model ({self.settings.embedding_model})."
            ) from exc
        if len(vectors) != len(texts) or any(not vector for vector in vectors):
            raise EmbeddingUnavailableError(
                "The embedding model returned an invalid response."
            )
        return [[float(value) for value in vector] for vector in vectors]

    # -- public API ---------------------------------------------------------

    def ingest(self, filename: str, data: bytes) -> DocumentSummary:
        """Index one upload and return its summary.

        Raises a subclass of :class:`IngestError` on any controlled failure.
        Chunks are written before the commit marker; a failed commit removes
        the just-written chunks so the document is never listed.
        """
        safe_name = _safe_filename(filename)
        if len(data) > self.settings.max_upload_bytes:
            raise DocumentTooLargeError(
                f"File exceeds the {self.settings.max_upload_bytes} byte limit."
            )
        document_format = _detect_format(safe_name)
        segments = (
            _extract_pdf(data)
            if document_format == "pdf"
            else _extract_text(data)
        )
        chunks = _split_segments(segments, self.settings)

        document_id = uuid.uuid4().hex
        vectors = self._embed([chunk.text for chunk in chunks])
        ids = [chunk_id(document_id, chunk.index) for chunk in chunks]
        metadatas = [
            _chunk_metadata(document_id, safe_name, document_format, chunk)
            for chunk in chunks
        ]

        client = self._client()
        try:
            documents = client.get_or_create_collection(
                name=DOCUMENTS_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            documents.upsert(
                ids=ids,
                embeddings=vectors,
                documents=[chunk.text for chunk in chunks],
                metadatas=metadatas,
            )
        except IngestError:
            raise
        except Exception as exc:
            raise StorageError("The document could not be stored.") from exc

        created_at = datetime.now(timezone.utc).isoformat()
        try:
            commits = client.get_or_create_collection(name=COMMIT_COLLECTION)
            # The marker carries an explicit dummy vector so Chroma never
            # invokes an embedding function when reading status.
            commits.upsert(
                ids=[document_id],
                embeddings=[[0.0]],
                documents=[safe_name],
                metadatas=[
                    {
                        "document_id": document_id,
                        "filename": safe_name,
                        "format": document_format,
                        "chunk_count": len(chunks),
                        "created_at": created_at,
                    }
                ],
            )
        except Exception as exc:
            try:
                documents.delete(ids=ids)
            except Exception:  # pragma: no cover - best-effort cleanup
                logger.exception("Failed to remove chunks after a failed commit.")
            raise StorageError("The document could not be committed.") from exc

        return DocumentSummary(
            document_id=document_id,
            filename=safe_name,
            format=document_format,
            chunk_count=len(chunks),
            created_at=created_at,
        )

    def list_documents(self) -> list[DocumentSummary]:
        """Return summaries of documents that completed indexing."""
        try:
            commits = self._client().get_or_create_collection(
                name=COMMIT_COLLECTION
            )
            result = commits.get(include=["metadatas"])
        except Exception as exc:
            raise StorageError("Indexed documents could not be read.") from exc

        summaries: list[DocumentSummary] = []
        for metadata in result.get("metadatas") or []:
            if not metadata:
                continue
            summaries.append(
                DocumentSummary(
                    document_id=str(metadata["document_id"]),
                    filename=str(metadata["filename"]),
                    format=str(metadata["format"]),  # type: ignore[arg-type]
                    chunk_count=int(metadata["chunk_count"]),
                    created_at=str(metadata["created_at"]),
                )
            )
        return sorted(summaries, key=lambda summary: summary.created_at)


class DocumentRetriever:
    """Rank committed chunks for a natural-language query.

    Only documents with a commit marker are searchable: their IDs are read
    first and applied as a Chroma ``where`` filter, so orphan chunks can never
    enter the candidate set. A missing marker collection is treated as a
    storage failure (fail closed) rather than as an empty index.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._embeddings = embeddings

    # -- internal helpers ---------------------------------------------------

    def _client(self) -> chromadb.ClientAPI:
        return _get_client(str(self.settings.data_dir / "chroma"))

    def _committed_ids(self, client: chromadb.ClientAPI) -> set[str]:
        """Read committed document IDs, failing closed on any storage error."""
        try:
            commits = client.get_or_create_collection(name=COMMIT_COLLECTION)
            result = commits.get(include=[])
        except Exception as exc:
            raise StorageError("Indexed documents could not be read.") from exc
        return {str(document_id) for document_id in result.get("ids") or []}

    def _embed_query(self, query: str) -> list[float]:
        embeddings = self._embeddings or _default_embeddings(self.settings)
        try:
            vector = embeddings.embed_query(query)
        except Exception as exc:
            raise EmbeddingUnavailableError(
                "The embedding model is unavailable. Start Ollama and install "
                f"the configured model ({self.settings.embedding_model})."
            ) from exc
        if not vector:
            raise EmbeddingUnavailableError(
                "The embedding model returned an invalid response."
            )
        return [float(value) for value in vector]

    # -- public API ---------------------------------------------------------

    def search(self, query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[SearchHit]:
        """Return up to ``limit`` ranked hits from committed documents only.

        Embedding is deferred until committed chunks are known to exist, so an
        empty or orphan-only index answers ``[]`` without calling Ollama.
        """
        try:
            client = self._client()
        except Exception as exc:
            raise StorageError("The document index could not be read.") from exc

        committed = self._committed_ids(client)
        if not committed:
            return []

        where = {"document_id": {"$in": sorted(committed)}}
        try:
            documents = client.get_or_create_collection(
                name=DOCUMENTS_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            candidates = documents.get(where=where, limit=1, include=[])
        except Exception as exc:
            raise StorageError("The document index could not be read.") from exc
        if not candidates.get("ids"):
            return []

        vector = self._embed_query(query)
        try:
            result = documents.query(
                query_embeddings=[vector],
                n_results=min(limit, DEFAULT_SEARCH_LIMIT),
                where=where,
                include=["metadatas", "documents"],
            )
        except Exception as exc:
            raise StorageError("The document index could not be read.") from exc

        hits: list[SearchHit] = []
        for chunk_identifier, text, metadata in zip(
            result.get("ids", [[]])[0],
            result.get("documents", [[]])[0],
            result.get("metadatas", [[]])[0],
        ):
            if not metadata:
                continue
            document_id = str(metadata["document_id"])
            if document_id not in committed:
                continue
            page = metadata.get("page")
            hits.append(
                SearchHit(
                    document_id=document_id,
                    chunk_id=str(chunk_identifier),
                    filename=str(metadata["filename"]),
                    excerpt=text or "",
                    page=int(page) if page is not None else None,
                )
            )
        return hits

