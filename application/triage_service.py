"""Application service: orchestrates ingestion and triage.

The reliability contract lives here, in code, not in a prompt:
- The generator is only called when runbook evidence survived the score
  threshold. No evidence -> explicit refusal, model never invoked.
- A generated answer that does not cite at least one of the retrieved
  chunks is rejected and replaced by the refusal. The model does not get
  the final word on whether it was grounded. Reject additional markers
  for unretrieved chunks before optional claim verification.
- When a claim verifier is wired, a cited answer whose claims do not
  match the cited chunks is also rejected. A marker proves a chunk
  exists; the verifier checks the claim next to it.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Optional

from domain.interfaces import (
    AbstractAnswerGenerator,
    AbstractClaimVerifier,
    AbstractDocumentRepository,
    AbstractEmbeddingService,
)
from domain.models import RunbookDocument, TriageAnswer, TriageQuery

REFUSAL = "No runbook evidence found. Escalate to a human; do not guess."
UNCITED_REFUSAL = (
    "Generated answer carried no valid citation and was rejected. "
    "Escalate to a human; do not guess."
)
UNRETRIEVED_CITATION_REFUSAL = (
    "Generated answer cited an unretrieved chunk and was rejected. "
    "Escalate to a human; do not guess."
)
UNSUPPORTED_REFUSAL = (
    "Generated answer cited evidence its claims do not match and was "
    "rejected. Escalate to a human; do not guess."
)


@dataclass(frozen=True)
class TriageResult:
    answer: TriageAnswer
    generated_text: Optional[str] = None
    rejection_reason: Optional[str] = None

    @property
    def is_grounded(self) -> bool:
        return self.answer.is_grounded and self.rejection_reason is None


class TriageService:
    def __init__(
        self,
        embedder: AbstractEmbeddingService,
        repository: AbstractDocumentRepository,
        generator: Optional[AbstractAnswerGenerator] = None,
        verifier: Optional[AbstractClaimVerifier] = None,
    ) -> None:
        self._embedder = embedder
        self._repository = repository
        self._generator = generator
        self._verifier = verifier

    def ingest(self, document: RunbookDocument, max_chars: int = 400) -> int:
        """Chunk, embed, and store a runbook. Returns the chunk count."""
        chunks = [
            dataclasses.replace(c, embedding=self._embedder.embed(c.text))
            for c in document.split(max_chars)
        ]
        self._repository.add(document, chunks)
        return len(chunks)

    def ask(self, text: str, top_k: int = 3, min_score: float = 0.2) -> TriageResult:
        query = TriageQuery(text, top_k=top_k, min_score=min_score)
        hits = self._repository.search(self._embedder.embed(text), top_k)
        answer = TriageAnswer.from_hits(query, hits)

        if not answer.is_grounded:
            return TriageResult(answer=answer)
        if self._generator is None:
            return TriageResult(answer=answer)

        generated = self._generator.generate(text, answer.citations)
        cited_ids = {f"[{c.chunk.chunk_id}]" for c in answer.citations}
        if not any(marker in generated for marker in cited_ids):
            return TriageResult(
                answer=answer,
                generated_text=None,
                rejection_reason=UNCITED_REFUSAL,
            )
        # Recognize the prompt's [document_id#index] format. Match exact
        # retrieved markers first, including existing nonstandard IDs.
        known = "|".join(re.escape(m) for m in sorted(cited_ids, key=len, reverse=True))
        markers = set(re.findall(rf"{known}|\[[^\[\]\r\n]+#[0-9]+\]", generated))
        if markers - cited_ids:
            return TriageResult(
                answer=answer,
                generated_text=None,
                rejection_reason=UNRETRIEVED_CITATION_REFUSAL,
            )
        if self._verifier is not None:
            verdict = self._verifier.verify(generated, answer.citations)
            if not verdict.supported:
                return TriageResult(
                    answer=answer,
                    generated_text=None,
                    rejection_reason=f"{UNSUPPORTED_REFUSAL} ({verdict.reason})",
                )
        return TriageResult(answer=answer, generated_text=generated)
