import asyncio
import re
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.models.schemas import IngestionStatus


@dataclass(slots=True)
class ChunkRecord:
    id: str
    document_id: str
    content: str
    metadata: dict[str, Any]
    embedding: list[float] | None = None


@dataclass(slots=True)
class DocumentRecord:
    id: str
    source_url: str
    status: IngestionStatus
    chunks: list[ChunkRecord] = field(default_factory=list)
    error: str | None = None
    index: faiss.IndexHNSWFlat | None = None
    bm25: BM25Okapi | None = None
    index_chunk_ids: list[str] = field(default_factory=list)


class InMemoryDocumentStore:
    def __init__(self) -> None:
        self._documents: dict[str, DocumentRecord] = {}
        self._lock = asyncio.Lock()

    async def create_document(self, source_url: str) -> DocumentRecord:
        async with self._lock:
            document = DocumentRecord(
                id=str(uuid4()),
                source_url=source_url,
                status=IngestionStatus.queued,
            )
            self._documents[document.id] = document
            return document

    async def set_status(
        self,
        document_id: str,
        status: IngestionStatus,
        error: str | None = None,
    ) -> None:
        async with self._lock:
            document = self._documents[document_id]
            document.status = status
            document.error = error

    async def save_chunks(self, document_id: str, chunks: list[ChunkRecord]) -> None:
        async with self._lock:
            document = self._documents[document_id]
            document.chunks = chunks
            document.index_chunk_ids = [chunk.id for chunk in chunks]
            document.bm25 = BM25Okapi([_tokenize(_searchable_text(chunk)) for chunk in chunks])

            vectors = np.array([chunk.embedding for chunk in chunks], dtype="float32")
            faiss.normalize_L2(vectors)
            dimension = vectors.shape[1]
            index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 80
            index.hnsw.efSearch = 64
            index.add(vectors)
            document.index = index
            document.status = IngestionStatus.completed
            document.error = None

    async def get_document(self, document_id: str) -> DocumentRecord | None:
        async with self._lock:
            return self._documents.get(document_id)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)?", text.lower())


def _searchable_text(chunk: ChunkRecord) -> str:
    metadata_text = " ".join(_flatten_metadata(chunk.metadata))
    return f"{chunk.content}\n{metadata_text}"


def _flatten_metadata(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [item for nested in value.values() for item in _flatten_metadata(nested)]
    if isinstance(value, list | tuple | set):
        return [item for nested in value for item in _flatten_metadata(nested)]
    return [str(value)]


document_store = InMemoryDocumentStore()
