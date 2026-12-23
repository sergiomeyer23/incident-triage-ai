"""Ports. The domain depends on these; adapters implement them."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from domain.models import ClaimVerdict, DocumentChunk, RunbookDocument, ScoredChunk


class AbstractEmbeddingService(ABC):
    @abstractmethod
    def embed(self, text: str) -> tuple[float, ...]:
        """Return a fixed-length vector for `text`."""


class AbstractDocumentRepository(ABC):
    @abstractmethod
    def add(self, document: RunbookDocument, chunks: Sequence[DocumentChunk]) -> None:
        """Persist a document and its (already embedded) chunks. Re-adding replaces."""

    @abstractmethod
    def get(self, document_id: str) -> RunbookDocument | None: ...

    @abstractmethod
    def search(self, query_vector: Sequence[float], top_k: int) -> list[ScoredChunk]:
        """Best chunks first, ranked by similarity."""


class AbstractAnswerGenerator(ABC):
    @abstractmethod
    def generate(self, query_text: str, citations: Sequence[ScoredChunk]) -> str:
        """Write an answer using ONLY the cited chunks.

        Every claim must carry a citation marker like [document_id#index].
        Implementations must never be called with empty citations: refusing
        is the domain's job, not the model's.
        """


class AbstractClaimVerifier(ABC):
    @abstractmethod
    def verify(self, answer_text: str, citations: Sequence[ScoredChunk]) -> ClaimVerdict:
        """Check each claim in `answer_text` against the chunks it cites.

        Must fail closed: anything it cannot confirm as supported comes
        back unsupported, so the service refuses instead of guessing.
        """
