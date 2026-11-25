"""Focused tests for document ingestion and the document API.

Embeddings are deterministic and local. Chroma runs as a real, temporary
persistent store per test, so persistence and metadata are exercised without
Ollama or network access.
"""

from __future__ import annotations

import hashlib
import io

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import ingest
import main
from ingest import COMMIT_COLLECTION, DOCUMENTS_COLLECTION, DocumentIngestor, Settings


class DeterministicEmbeddings(Embeddings):
    """Deterministic embeddings with an optional simulated failure."""

    def __init__(self, dimensions: int = 8, *, fail: bool = False) -> None:
        self._dimensions = dimensions
        self._fail = fail

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._fail:
            raise RuntimeError("connection to ollama refused")
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[index] / 255.0 for index in range(self._dimensions)]


def build_text_pdf(pages: list[str]) -> bytes:
    """Build a small, real PDF where each page contains extractable text."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        stream = DecodedStreamObject()
        parts = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for line in text.splitlines() or [""]:
            escaped = (
                line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            )
            parts.append(f"({escaped}) Tj T*")
        parts.append("ET")
        stream.set_data(" ".join(parts).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font_reference}
                )
            }
        )
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "local-data",
        max_upload_bytes=16 * 1024,
        chunk_size=120,
        chunk_overlap=20,
    )


@pytest.fixture
def ingestor(settings: Settings) -> DocumentIngestor:
    return DocumentIngestor(settings, embeddings=DeterministicEmbeddings())


@pytest.fixture
def client(ingestor: DocumentIngestor):
    main.app.dependency_overrides[main.get_ingestor] = lambda: ingestor
    with TestClient(main.app) as test_client:
        yield test_client
    main.app.dependency_overrides.clear()


def _upload(client: TestClient, filename: str, payload: bytes, media_type: str):
    return client.post(
        "/documents",
        files={"file": (filename, payload, media_type)},
    )


def _chunk_records(ingestor: DocumentIngestor) -> dict[str, list]:
    return ingestor._client().get_or_create_collection(
        name=DOCUMENTS_COLLECTION
    ).get(include=["metadatas", "documents"])


def test_index_txt_and_list(client: TestClient) -> None:
    response = _upload(
        client,
        "notes.txt",
        b"FastAPI resolves routes before handlers run.\n" * 10,
        "text/plain",
    )

    assert response.status_code == 201
    body = response.json()
    assert body["format"] == "txt"
    assert body["status"] == "indexed"
    assert body["chunk_count"] >= 1

    listing = client.get("/documents")
    assert listing.status_code == 200
    assert [item["document_id"] for item in listing.json()] == [
        body["document_id"]
    ]


def test_index_markdown_chunks_carry_source_metadata(
    client: TestClient, ingestor: DocumentIngestor
) -> None:
    response = _upload(
        client,
        "guide.md",
        b"# Guide\n\nChunking keeps source metadata.\n\n" * 8,
        "text/markdown",
    )
    assert response.status_code == 201
    body = response.json()

    records = _chunk_records(ingestor)
    assert len(records["ids"]) == body["chunk_count"]
    for metadata in records["metadatas"]:
        assert metadata["document_id"] == body["document_id"]
        assert metadata["filename"] == "guide.md"
        assert metadata["format"] == "markdown"
        assert "page" not in metadata
    indexes = sorted(int(metadata["chunk_index"]) for metadata in records["metadatas"])
    assert indexes == list(range(len(indexes)))


def test_pdf_preserves_one_based_page_numbers(
    client: TestClient, ingestor: DocumentIngestor
) -> None:
    payload = build_text_pdf(
        ["Alpha page one content.", "Beta page two content."]
    )
    response = _upload(client, "manual.pdf", payload, "application/pdf")
    assert response.status_code == 201

    records = _chunk_records(ingestor)
    text_by_page: dict[int, list[str]] = {}
    for text, metadata in zip(records["documents"], records["metadatas"]):
        text_by_page.setdefault(int(metadata["page"]), []).append(text)

    assert set(text_by_page) == {1, 2}
    assert "Alpha" in " ".join(text_by_page[1])
    assert "Beta" in " ".join(text_by_page[2])


@pytest.mark.parametrize("filename", ["slides.docx", "archive.zip", "noextension"])
def test_unsupported_formats_are_rejected(client: TestClient, filename: str) -> None:
    response = _upload(client, filename, b"some bytes", "application/octet-stream")

    assert response.status_code == 415
    assert client.get("/documents").json() == []


@pytest.mark.parametrize(
    ("filename", "payload", "media_type"),
    [
        ("broken.pdf", b"not a pdf", "application/pdf"),
        ("invalid.txt", b"\xff\xfe\x00bad bytes", "text/plain"),
        ("empty.txt", b"   \n\t  ", "text/plain"),
    ],
)
def test_invalid_documents_are_rejected_without_indexing(
    client: TestClient, filename: str, payload: bytes, media_type: str
) -> None:
    response = _upload(client, filename, payload, media_type)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail
    assert "Traceback" not in detail
    assert client.get("/documents").json() == []


def test_oversized_upload_is_rejected(client: TestClient) -> None:
    response = _upload(client, "large.txt", b"a" * (16 * 1024 + 1), "text/plain")

    assert response.status_code == 413
    assert client.get("/documents").json() == []


def test_filename_is_not_used_as_a_path(
    client: TestClient, ingestor: DocumentIngestor
) -> None:
    response = _upload(
        client, "../../evil.txt", b"Text that is safe to index.", "text/plain"
    )

    assert response.status_code == 201
    assert response.json()["filename"] == "evil.txt"
    records = _chunk_records(ingestor)
    assert {metadata["filename"] for metadata in records["metadatas"]} == {
        "evil.txt"
    }


def test_embedding_failure_is_controlled_and_document_stays_hidden(
    settings: Settings,
) -> None:
    failing = DocumentIngestor(
        settings, embeddings=DeterministicEmbeddings(fail=True)
    )
    main.app.dependency_overrides[main.get_ingestor] = lambda: failing
    try:
        with TestClient(main.app) as test_client:
            response = _upload(
                test_client, "notes.txt", b"Some indexable text.", "text/plain"
            )
            assert response.status_code == 503
            assert "Ollama" in response.json()["detail"]
            assert test_client.get("/documents").json() == []
    finally:
        main.app.dependency_overrides.clear()

    stored = failing._client().get_or_create_collection(
        name=DOCUMENTS_COLLECTION
    ).count()
    assert stored == 0


def test_failed_commit_hides_document_and_removes_chunks(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    persistent = ingest._get_client(str(settings.data_dir / "chroma"))

    class FailingCommitCollection:
        def __init__(self, inner) -> None:
            self._inner = inner

        def upsert(self, **kwargs):
            raise RuntimeError("disk is full")

        def __getattr__(self, name):
            return getattr(self._inner, name)

    class FailingCommitClient:
        def get_or_create_collection(self, name, **kwargs):
            collection = persistent.get_or_create_collection(name=name, **kwargs)
            if name == COMMIT_COLLECTION:
                return FailingCommitCollection(collection)
            return collection

    monkeypatch.setattr(ingest, "_get_client", lambda _path: FailingCommitClient())
    broken = DocumentIngestor(settings, embeddings=DeterministicEmbeddings())
    main.app.dependency_overrides[main.get_ingestor] = lambda: broken
    try:
        with TestClient(main.app) as test_client:
            response = _upload(
                test_client, "notes.txt", b"Some indexable text.", "text/plain"
            )
            assert response.status_code == 500
            assert "disk is full" not in response.json()["detail"]
            assert test_client.get("/documents").json() == []
    finally:
        main.app.dependency_overrides.clear()

    documents = persistent.get_or_create_collection(name=DOCUMENTS_COLLECTION)
    assert documents.count() == 0
    assert persistent.get_or_create_collection(name=COMMIT_COLLECTION).count() == 0


def test_indexed_documents_persist_across_ingestor_instances(
    settings: Settings,
) -> None:
    first = DocumentIngestor(settings, embeddings=DeterministicEmbeddings())
    summary = first.ingest("persist.txt", b"Persistent ingestion content.")

    ingest._get_client.cache_clear()
    second = DocumentIngestor(settings, embeddings=DeterministicEmbeddings())
    listed = second.list_documents()

    assert [item.document_id for item in listed] == [summary.document_id]
    assert listed[0].chunk_count == summary.chunk_count
