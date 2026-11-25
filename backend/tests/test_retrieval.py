"""Focused tests for semantic retrieval and the search API.

Each test writes to a real temporary Chroma store with explicitly chosen
vectors, so ranking, metadata, and commit filtering are exercised without
Ollama or network access.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

import ingest
import main
from ingest import (
    COMMIT_COLLECTION,
    DOCUMENTS_COLLECTION,
    DocumentRetriever,
    Settings,
)

QUERY = "which framework handles routing"


def _unit(degrees: float) -> list[float]:
    """Return a unit vector at ``degrees`` from the query direction [1, 0]."""
    radians = math.radians(degrees)
    return [math.cos(radians), math.sin(radians)]


class ControlledEmbeddings(Embeddings):
    """Return fixed query vectors and count calls; optionally fail."""

    def __init__(self, query_vector: list[float], *, fail_query: bool = False) -> None:
        self._query_vector = query_vector
        self._fail_query = fail_query
        self.query_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("Retrieval must not embed stored documents.")

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        if self._fail_query:
            raise RuntimeError("connection to ollama refused")
        return list(self._query_vector)


@dataclass(frozen=True)
class SeedChunk:
    document_id: str
    chunk_index: int
    filename: str
    text: str
    vector: list[float] = field(repr=False)
    page: int | None = None
    format: str = "txt"


def _seed_chunks(settings: Settings, chunks: list[SeedChunk]) -> None:
    client = ingest._get_client(str(settings.data_dir / "chroma"))
    collection = client.get_or_create_collection(
        name=DOCUMENTS_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    metadatas = []
    for chunk in chunks:
        metadata: dict[str, str | int] = {
            "document_id": chunk.document_id,
            "filename": chunk.filename,
            "format": chunk.format,
            "chunk_index": chunk.chunk_index,
        }
        if chunk.page is not None:
            metadata["page"] = chunk.page
        metadatas.append(metadata)
    collection.upsert(
        ids=[ingest.chunk_id(chunk.document_id, chunk.chunk_index) for chunk in chunks],
        embeddings=[chunk.vector for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=metadatas,
    )


def _commit(
    settings: Settings,
    document_id: str,
    filename: str,
    document_format: str,
    chunk_count: int,
) -> None:
    client = ingest._get_client(str(settings.data_dir / "chroma"))
    commits = client.get_or_create_collection(name=COMMIT_COLLECTION)
    commits.upsert(
        ids=[document_id],
        embeddings=[[0.0]],
        documents=[filename],
        metadatas=[
            {
                "document_id": document_id,
                "filename": filename,
                "format": document_format,
                "chunk_count": chunk_count,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "local-data")


@pytest.fixture
def client_factory(settings: Settings):
    clients: list[TestClient] = []

    def _factory(embeddings: Embeddings) -> TestClient:
        retriever = DocumentRetriever(settings, embeddings=embeddings)
        main.app.dependency_overrides[main.get_retriever] = lambda: retriever
        client = TestClient(main.app)
        client.__enter__()
        clients.append(client)
        return client

    yield _factory

    for client in clients:
        client.__exit__(None, None, None)
    main.app.dependency_overrides.clear()


def test_search_returns_top_four_with_source_metadata(
    settings: Settings, client_factory
) -> None:
    _seed_chunks(
        settings,
        [
            SeedChunk("doc-a", 0, "guide.md", "alpha chunk", _unit(0), format="markdown"),
            SeedChunk("doc-a", 1, "guide.md", "beta chunk", _unit(12), format="markdown"),
            SeedChunk("doc-b", 0, "manual.pdf", "gamma page", _unit(6), page=2, format="pdf"),
            SeedChunk("doc-b", 1, "manual.pdf", "delta page", _unit(18), page=2, format="pdf"),
            SeedChunk("doc-c", 0, "misc.txt", "epsilon chunk", _unit(90)),
        ],
    )
    for document_id, filename, document_format, count in [
        ("doc-a", "guide.md", "markdown", 2),
        ("doc-b", "manual.pdf", "pdf", 2),
        ("doc-c", "misc.txt", "txt", 1),
    ]:
        _commit(settings, document_id, filename, document_format, count)

    client = client_factory(ControlledEmbeddings([1.0, 0.0]))
    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 200
    hits = response.json()
    assert [hit["chunk_id"] for hit in hits] == [
        "doc-a:00000",
        "doc-b:00000",
        "doc-a:00001",
        "doc-b:00001",
    ]
    assert [hit["document_id"] for hit in hits] == ["doc-a", "doc-b", "doc-a", "doc-b"]
    assert [hit["filename"] for hit in hits] == [
        "guide.md",
        "manual.pdf",
        "guide.md",
        "manual.pdf",
    ]
    assert [hit["excerpt"] for hit in hits] == [
        "alpha chunk",
        "gamma page",
        "beta chunk",
        "delta page",
    ]
    assert hits[0]["document_id"] != hits[1]["document_id"]  # two supporting documents
    assert "page" not in hits[0]
    assert hits[1]["page"] == 2
    assert "page" not in hits[2]
    assert hits[3]["page"] == 2


def test_orphan_chunks_cannot_displace_committed_hits(
    settings: Settings, client_factory
) -> None:
    committed = [
        SeedChunk("trusted.txt", index, "trusted.txt", f"trusted {index}", _unit(30 + index * 10))
        for index in range(4)
    ]
    orphans = [
        SeedChunk("orphan-1", index, "orphan.txt", f"orphan {index}", _unit(0))
        for index in range(6)
    ]
    _seed_chunks(settings, committed + orphans)
    _commit(settings, "trusted.txt", "trusted.txt", "txt", 4)

    client = client_factory(ControlledEmbeddings([1.0, 0.0]))
    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 200
    hits = response.json()
    assert [hit["chunk_id"] for hit in hits] == [
        "trusted.txt:00000",
        "trusted.txt:00001",
        "trusted.txt:00002",
        "trusted.txt:00003",
    ]
    assert all(hit["document_id"] == "trusted.txt" for hit in hits)
    assert all(hit["document_id"] != "orphan-1" for hit in hits)


def test_empty_index_returns_empty_without_embedding(
    settings: Settings, client_factory
) -> None:
    embeddings = ControlledEmbeddings([1.0, 0.0], fail_query=True)
    client = client_factory(embeddings)

    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 200
    assert response.json() == []
    assert embeddings.query_calls == 0


def test_only_orphan_chunks_return_empty_without_embedding(
    settings: Settings, client_factory
) -> None:
    _seed_chunks(
        settings,
        [SeedChunk("orphan-1", 0, "orphan.txt", "orphan chunk", _unit(0))],
    )
    embeddings = ControlledEmbeddings([1.0, 0.0], fail_query=True)
    client = client_factory(embeddings)

    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 200
    assert response.json() == []
    assert embeddings.query_calls == 0


@pytest.mark.parametrize("query", ["", "   \n\t "])
def test_blank_query_is_rejected_before_searching(
    settings: Settings, client_factory, query: str
) -> None:
    embeddings = ControlledEmbeddings([1.0, 0.0], fail_query=True)
    client = client_factory(embeddings)

    response = client.post("/search", json={"query": query})

    assert response.status_code == 422
    assert embeddings.query_calls == 0


def test_missing_embedding_model_returns_controlled_503(
    settings: Settings, client_factory
) -> None:
    _seed_chunks(
        settings,
        [SeedChunk("doc-a", 0, "guide.md", "alpha chunk", _unit(0))],
    )
    _commit(settings, "doc-a", "guide.md", "txt", 1)
    embeddings = ControlledEmbeddings([1.0, 0.0], fail_query=True)
    client = client_factory(embeddings)

    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "Ollama" in detail
    assert "Traceback" not in detail
    assert embeddings.query_calls == 1


def test_storage_failure_returns_controlled_500(
    settings: Settings, client_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = client_factory(ControlledEmbeddings([1.0, 0.0]))
    monkeypatch.setattr(
        ingest,
        "_get_client",
        lambda _path: (_ for _ in ()).throw(RuntimeError("disk is unavailable")),
    )

    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "disk is unavailable" not in detail
    assert "Traceback" not in detail


def test_marker_read_failure_fails_closed(
    settings: Settings, client_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    embeddings = ControlledEmbeddings([1.0, 0.0])
    client = client_factory(embeddings)

    class BrokenCommits:
        def get(self, **kwargs):
            raise RuntimeError("markers are unavailable")

    class BrokenClient:
        def get_or_create_collection(self, name, **kwargs):
            if name == COMMIT_COLLECTION:
                return BrokenCommits()
            raise AssertionError("chunks must not be read when markers fail")

    monkeypatch.setattr(ingest, "_get_client", lambda _path: BrokenClient())

    response = client.post("/search", json={"query": QUERY})

    assert response.status_code == 500
    assert response.json()["detail"] == "Indexed documents could not be read."
    assert embeddings.query_calls == 0
