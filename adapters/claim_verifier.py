"""Deterministic, offline claim verifier.

A citation marker only proves a chunk exists. This verifier checks the
claim sitting next to the marker against that chunk's text, sentence by
sentence, and fails closed. It catches the mechanical ways a cited answer
can still be wrong:

- invented steps: claim terms that never appear in the cited evidence
- negated instructions: "do not roll back" / "without checking" when the
  runbook affirms that action (unless the runbook prohibits it too, in
  which case the answer is restating the prohibition)
- affirmed prohibitions: doing the thing the runbook says never to do
  (unconditional prohibitions only; conditional ones like "never promote
  while..." depend on state this checker cannot see)
- dismissed conditions: "even if replication lag is above zero" when the
  runbook requires that condition, and numeric contradictions of a
  required value ("lag is zero" vs "lag is above zero")
- reversed order: "investigate first, roll back after" when the runbook
  orders the same two actions the other way

Honest limit: this is a guardrail, not semantic proof. A paraphrase that
flips meaning with fresh vocabulary can pass the overlap gate. For real
deployments, wire the independent LLM judge
(`OpenAICompatibleClaimVerifier`) behind the same port; this adapter
exists so the contract is testable offline, with zero keys, exactly like
the fake embedding and repository adapters.
"""
from __future__ import annotations

import re
from typing import Sequence

from domain.interfaces import AbstractClaimVerifier
from domain.models import ClaimVerdict, ScoredChunk

_MARKER = re.compile(r"\[([A-Za-z0-9_.-]+#\d+)\]")
_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"[^.!?]+[.!?]?")

_STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "at", "for",
    "with", "is", "are", "be", "it", "its", "this", "that", "then",
    "than", "as", "by", "from", "into", "if", "when", "while", "after",
    "before", "only", "first", "anything", "something", "which", "what",
    "whether", "still", "genuinely", "immediately", "even", "all",
}

_NEGATION = re.compile(
    r"\b(?:do not|don't|does not|never|must not|should not|without|not)\s+"
    r"(?:\w+ly\s+)?([a-z]+)"
)
_PROHIBITION = re.compile(
    r"\b(?:do not|don't|never|must not|should not)\s+(?:\w+ly\s+)?([a-z]+)"
)
_DISMISSIVE = re.compile(r"\b(?:even if|regardless of|whether or not|no matter)\b")
_CONDITIONAL = {"while", "if", "when", "until", "before", "after", "unless"}
_NONZERO = re.compile(r"\b(?:above zero|not zero|greater than zero|non-?zero)\b")


def _stem(word: str) -> str:
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if len(word) >= 4 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]  # debugging -> debugg -> debug
    if word.endswith("e") and len(word) >= 4:
        word = word[:-1]  # promote -> promot, matching promoting
    return word


def _tokens(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower())]


def _content_tokens(text: str) -> list[str]:
    return [t for t in _tokens(text) if t not in _STOPWORDS and len(t) > 2]


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.findall(text) if s.strip()]


class DeterministicClaimVerifier(AbstractClaimVerifier):
    """Offline guardrail verifier. See module docstring for its limits."""

    def __init__(self, min_overlap: float = 0.5) -> None:
        self._min_overlap = min_overlap

    def verify(
        self, answer_text: str, citations: Sequence[ScoredChunk]
    ) -> ClaimVerdict:
        by_id = {c.chunk.chunk_id: c.chunk.text for c in citations}
        if not by_id:
            return ClaimVerdict(False, "no citations to verify against")

        for sentence in _sentences(answer_text):
            markers = _MARKER.findall(sentence)
            claim = _MARKER.sub("", sentence).strip(" .")
            if not claim:
                continue
            if not markers:
                return ClaimVerdict(
                    False, f"claim carries no citation: {claim!r}"
                )
            unknown = [m for m in markers if m not in by_id]
            if unknown:
                return ClaimVerdict(
                    False, f"claim cites unretrieved chunk {unknown[0]}"
                )
            evidence = "\n".join(by_id[m] for m in markers)
            verdict = self._check_sentence(claim, evidence)
            if not verdict.supported:
                return verdict
        return ClaimVerdict(True, "every claim matches its cited evidence")

    def _check_sentence(self, claim: str, evidence: str) -> ClaimVerdict:
        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        claim_tokens = _content_tokens(claim)
        evidence_tokens = set(_content_tokens(evidence))

        # 1. Invented steps: the claim's terms must live in the evidence.
        if claim_tokens:
            overlap = (
                sum(t in evidence_tokens for t in claim_tokens)
                / len(claim_tokens)
            )
            if overlap < self._min_overlap:
                missing = sorted({t for t in claim_tokens
                                  if t not in evidence_tokens})
                return ClaimVerdict(
                    False,
                    "claim terms absent from cited evidence: "
                    + ", ".join(missing),
                )

        evidence_sentences = _sentences(evidence_lower)
        prohibited = {
            _stem(m.group(1))
            for s in evidence_sentences
            for m in _PROHIBITION.finditer(s)
        }
        affirmed_tokens = set()
        for s in evidence_sentences:
            if not _PROHIBITION.search(s):
                affirmed_tokens.update(_content_tokens(s))

        negated_in_claim = {
            _stem(m.group(1)) for m in _NEGATION.finditer(claim_lower)
        }

        # 2. Negated instruction: the answer forbids what the runbook
        #    affirms, and the runbook does not forbid it too.
        for verb in sorted(negated_in_claim):
            if verb in affirmed_tokens and verb not in prohibited:
                return ClaimVerdict(
                    False,
                    f"claim negates '{verb}', which the cited runbook "
                    "affirms",
                )

        # 3. Affirmed prohibition: the answer does what the runbook
        #    unconditionally forbids.
        for s in evidence_sentences:
            if _CONDITIONAL & set(_WORD.findall(s)):
                continue  # conditional prohibition: state-dependent
            for m in _PROHIBITION.finditer(s):
                verb = _stem(m.group(1))
                if verb in claim_tokens and verb not in negated_in_claim:
                    return ClaimVerdict(
                        False,
                        f"claim affirms '{verb}', which the cited runbook "
                        "prohibits",
                    )

        # 4. Dismissed or contradicted required condition.
        if _DISMISSIVE.search(claim_lower):
            after = _DISMISSIVE.split(claim_lower, maxsplit=1)[1]
            dismissed = set(_content_tokens(after)) & evidence_tokens
            if dismissed:
                return ClaimVerdict(
                    False,
                    "claim dismisses a condition the cited runbook "
                    "requires: " + ", ".join(sorted(dismissed)),
                )
        if _NONZERO.search(claim_lower) and "is zero" in evidence_lower:
            return ClaimVerdict(
                False,
                "claim contradicts a required zero value in the cited "
                "runbook",
            )

        # 5. Reversed order: same two actions, opposite first/after.
        claim_first = self._first_tokens(claim_lower)
        evidence_first = self._first_tokens(evidence_lower)
        if claim_first and evidence_first and not (claim_first & evidence_first):
            claim_after = {
                _stem(w)
                for w in re.findall(r"([a-z]+)\s+after\b", claim_lower)
            }
            if claim_first & evidence_tokens and claim_after & evidence_first:
                return ClaimVerdict(
                    False,
                    "claim reverses the action order in the cited runbook",
                )

        return ClaimVerdict(True, "claim matches its cited evidence")

    @staticmethod
    def _first_tokens(text: str) -> set[str]:
        return {
            _stem(w) for w in re.findall(r"([a-z]+)\s+first\b", text)
        }
