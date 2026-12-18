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

from adapters.fake_embedding import FakeEmbeddingService
from adapters.fake_repository import FakeDocumentRepository
from application.triage_service import TriageService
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


def write_report(results: list[CaseResult], metrics: dict, real: bool) -> Path:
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
    path = write_report(results, metrics, args.real)
    for key, value in metrics.items():
        print(f"{key}: {value:.0%}" if isinstance(value, float) else f"{key}: {value}")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
