"""Pure domain objects. No framework, DB, or model-API imports allowed here."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence


@dataclass(frozen=True)
class DocumentChunk:
    """A citable slice of a runbook. `source_id` + `index` make it traceable."""
    chunk_id: str
    document_id: str
    index: int
    text: str
    embedding: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("DocumentChunk text must not be empty")


@dataclass(frozen=True)
class RunbookDocument:
    document_id: str
    title: str
    body: str

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("RunbookDocument requires a document_id")

    def split(self, max_chars: int = 400) -> list[DocumentChunk]:
        """Split on blank lines (paragraph = one step/idea), packing up to max_chars."""
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        paragraphs = [p.strip() for p in self.body.split("\n\n") if p.strip()]
        packed: list[str] = []
        current = ""
        for para in paragraphs:
            if current and len(current) + len(para) + 2 > max_chars:
                packed.append(current)
                current = para
            else:
                current = f"{current}\n\n{para}" if current else para
        if current:
            packed.append(current)
        return [
            DocumentChunk(f"{self.document_id}#{i}", self.document_id, i, text)
            for i, text in enumerate(packed)
        ]


@dataclass(frozen=True)
class TriageQuery:
    text: str
    top_k: int = 3
    min_score: float = 0.2

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("TriageQuery text must not be empty")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")


@dataclass(frozen=True)
class ScoredChunk:
    chunk: DocumentChunk
    score: float


@dataclass(frozen=True)
class TriageAnswer:
    """Either grounded (has citations) or an explicit refusal. Never ungrounded prose."""
    query: TriageQuery
    citations: Sequence[ScoredChunk] = field(default_factory=tuple)
    message: Optional[str] = None

    @property
    def is_grounded(self) -> bool:
        return len(self.citations) > 0

    @classmethod
    def from_hits(cls, query: TriageQuery, hits: Sequence[ScoredChunk]) -> "TriageAnswer":
        kept = tuple(h for h in hits if h.score >= query.min_score)
        if not kept:
            return cls(query, (), "No runbook evidence found. Escalate to a human; do not guess.")
        return cls(query, kept, None)


@dataclass(frozen=True)
class ClaimVerdict:
    """Whether an answer's claims are supported by the chunks it cites.

    A citation marker proves a chunk exists. This verdict is the second,
    separate check: the claim next to the marker must match that chunk.
    """
    supported: bool
    reason: str
