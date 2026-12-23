"""Evaluation harness: labeled cases, hard numbers, no vibes.

Each case is a query with either an expected source document or `null`,
meaning the correct behavior is refusal. The harness measures:

- retrieval hit rate: answerable cases whose top citation comes from the
  expected document
- refusal accuracy: no-evidence cases that were actually refused
- false refusal rate: answerable cases wrongly refused
- grounded rate: answers carrying at least one citation above threshold

Run it offline with the deterministic fakes (default) to verify the
pipeline contract, or with real adapters (--real) to measure model quality:

    python -m eval.run_eval            # fakes, offline, reproducible
    python -m eval.run_eval --real     # uses TRIAGE_* env configuration

Writes eval/REPORT.md and prints the summary.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from adapters.claim_verifier import DeterministicClaimVerifier
from adapters.fake_embedding import FakeEmbeddingService
from adapters.fake_repository import FakeDocumentRepository
from application.triage_service import TriageService
from domain.interfaces import AbstractAnswerGenerator
from domain.models import RunbookDocument

ROOT = Path(__file__).resolve().parent.parent


def load_runbooks(directory: Path) -> list[RunbookDocument]:
    docs = []
    for path in sorted(directory.glob("*.md")):
        body = path.read_text(encoding="utf-8")
        title = body.splitlines()[0].lstrip("# ").strip() if body else path.stem
        docs.append(RunbookDocument(path.stem, title, body))
    return docs


@dataclass
class CaseResult:
    query: str
    expected_document: str | None
    top_document: str | None
    grounded: bool

    @property
    def correct(self) -> bool:
        if self.expected_document is None:
            return not self.grounded
        return self.grounded and self.top_document == self.expected_document


def build_service(real: bool) -> TriageService:
    if real:
        from adapters.openai_compatible import OpenAICompatibleEmbeddingService

        embedder = OpenAICompatibleEmbeddingService()
    else:
        embedder = FakeEmbeddingService()
    service = TriageService(embedder, FakeDocumentRepository())
    for doc in load_runbooks(ROOT / "examples" / "runbooks"):
        service.ingest(doc)
    return service


def run(real: bool = False) -> tuple[list[CaseResult], dict]:
    service = build_service(real)
    cases = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        outcome = service.ask(case["query"])
        citations = outcome.answer.citations
        results.append(
            CaseResult(
                query=case["query"],
                expected_document=case["expected_document"],
                top_document=citations[0].chunk.document_id if citations else None,
                grounded=outcome.is_grounded,
            )
        )

    answerable = [r for r in results if r.expected_document is not None]
    refusal = [r for r in results if r.expected_document is None]
    metrics = {
        "cases": len(results),
        "retrieval_hit_rate": (
            sum(r.correct for r in answerable) / len(answerable) if answerable else 0.0
        ),
        "refusal_accuracy": (
            sum(r.correct for r in refusal) / len(refusal) if refusal else 0.0
        ),
        "false_refusal_rate": (
            sum(not r.grounded for r in answerable) / len(answerable)
            if answerable
            else 0.0
        ),
        "overall_accuracy": sum(r.correct for r in results) / len(results),
    }
    return results, metrics


class _StubGenerator(AbstractAnswerGenerator):
    """Returns a fixed answer, so claim cases test the guardrail, not a model."""

    def __init__(self, answer: str) -> None:
        self._answer = answer

    def generate(self, query_text, citations):
        return self._answer


@dataclass
class ClaimResult:
    query: str
    answer: str
    supported: bool
    accepted: bool

    @property
    def correct(self) -> bool:
        return self.accepted == self.supported


def run_claim_cases() -> tuple[list[ClaimResult], dict]:
    """Citation fixed, claim flipped: does the guardrail catch unsupported claims?

    Each case pairs a retrieved citation with a pre-written answer. Supported
    answers restate the runbook; unsupported ones flip its condition, action
    or order, or invent a step, while keeping the citation marker. The
    deterministic claim verifier must accept the supported ones and reject
    the rest. Offline this measures the guardrail contract; semantic
    paraphrase flips are the LLM judge's job in --real deployments.
    """
    cases = json.loads((ROOT / "eval" / "claim_cases.json").read_text(encoding="utf-8"))
    results = []
    for case in cases:
        service = TriageService(
            FakeEmbeddingService(),
            FakeDocumentRepository(),
            generator=_StubGenerator(case["answer"]),
            verifier=DeterministicClaimVerifier(),
        )
        for doc in load_runbooks(ROOT / "examples" / "runbooks"):
            service.ingest(doc)
        outcome = service.ask(case["query"])
        results.append(
            ClaimResult(
                query=case["query"],
                answer=case["answer"],
                supported=case["supported"],
                accepted=outcome.generated_text is not None,
            )
        )
    unsupported = [r for r in results if not r.supported]
    supported = [r for r in results if r.supported]
    metrics = {
        "claim_cases": len(results),
        "supported_accepted_rate": (
            sum(r.accepted for r in supported) / len(supported) if supported else 0.0
        ),
        "unsupported_rejected_rate": (
            sum(not r.accepted for r in unsupported) / len(unsupported)
            if unsupported
            else 0.0
        ),
    }
    return results, metrics


def write_report(results: list[CaseResult], metrics: dict, real: bool, claim_results=None, claim_metrics=None) -> Path:
    mode = "real adapters" if real else "deterministic fakes (offline)"
    lines = [
        "# Evaluation report",
        "",
        f"Mode: {mode}. Cases: {metrics['cases']}.",
        "",
        f"- Retrieval hit rate: {metrics['retrieval_hit_rate']:.0%}",
        f"- Refusal accuracy: {metrics['refusal_accuracy']:.0%}",
        f"- False refusal rate: {metrics['false_refusal_rate']:.0%}",
        f"- Overall accuracy: {metrics['overall_accuracy']:.0%}",
        "",
        "| Query | Expected | Top citation | Grounded | Correct |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.query} | {r.expected_document or 'refuse'} | "
            f"{r.top_document or '-'} | {'yes' if r.grounded else 'no'} | "
            f"{'yes' if r.correct else 'NO'} |"
        )
    if claim_results is not None and claim_metrics is not None:
        lines += [
            "",
            "## Claim verification",
            "",
            "Citation fixed, claim flipped. Supported answers restate the "
            "runbook; unsupported ones invert its condition or action while "
            "keeping the citation marker.",
            "",
            f"- Supported answers accepted: {claim_metrics['supported_accepted_rate']:.0%}",
            f"- Unsupported answers rejected: {claim_metrics['unsupported_rejected_rate']:.0%}",
            "",
            "| Answer | Supported by citation | Accepted | Correct |",
            "|---|---|---|---|",
        ]
        for r in claim_results:
            lines.append(
                f"| {r.answer} | {'yes' if r.supported else 'no'} | "
                f"{'yes' if r.accepted else 'no'} | {'yes' if r.correct else 'NO'} |"
            )
        lines += [
            "",
            "A citation marker proves a chunk exists; the claim verifier "
            "checks the claim next to it against that chunk and fails "
            "closed. Offline this is the deterministic guardrail "
            "(invented terms, negated instructions, affirmed "
            "prohibitions, dismissed conditions, reversed order). It is "
            "not semantic proof: wire the independent LLM judge behind "
            "the same port for real deployments.",
        ]
    lines += [
        "",
        "Note: with the fakes this measures the pipeline contract "
        "(chunking, threshold, refusal), not model quality. "
        "Run with `--real` for model numbers.",
        "",
    ]
    path = ROOT / "eval" / "REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="use TRIAGE_* adapters")
    args = parser.parse_args()
    results, metrics = run(real=args.real)
    claim_results, claim_metrics = run_claim_cases()
    path = write_report(results, metrics, args.real, claim_results, claim_metrics)
    for key, value in metrics.items():
        print(f"{key}: {value:.0%}" if isinstance(value, float) else f"{key}: {value}")
    for key, value in claim_metrics.items():
        print(f"{key}: {value:.0%}" if isinstance(value, float) else f"{key}: {value}")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
