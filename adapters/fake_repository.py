"""In-memory repository using brute-force cosine similarity."""
from __future__ import annotations

import math
from typing import Sequence

from domain.interfaces import AbstractDocumentRepository
from domain.models import DocumentChunk, RunbookDocument, ScoredChunk


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


class FakeDocumentRepository(AbstractDocumentRepository):
    def __init__(self) -> None:
        self._documents: dict[str, RunbookDocument] = {}
        self._chunks: dict[str, list[DocumentChunk]] = {}

    def add(self, document: RunbookDocument, chunks: Sequence[DocumentChunk]) -> None:
        self._documents[document.document_id] = document
        self._chunks[document.document_id] = list(chunks)  # replace, never duplicate

    def get(self, document_id: str) -> RunbookDocument | None:
        return self._documents.get(document_id)

    def search(self, query_vector: Sequence[float], top_k: int) -> list[ScoredChunk]:
        scored = [
            ScoredChunk(c, cosine_similarity(query_vector, c.embedding))
            for chunks in self._chunks.values()
            for c in chunks
            if c.embedding
        ]
        # Tie-break on chunk_id so ordering is fully deterministic.
        scored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return scored[:top_k]
