"""Command-line surface.

    python -m cli ask "postgres primary unreachable, what now?"
    python -m cli ask "..." --real          # TRIAGE_* env adapters + LLM
    python -m cli ask "..." --runbooks path/to/runbooks

Without --real it runs fully offline on the deterministic fakes and prints
the retrieved evidence. With --real it embeds and generates through any
OpenAI-compatible API; the generated answer is rejected if it carries no
valid citation, or if the independent claim verifier judges that its
claims do not match the chunks it cites.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from adapters.fake_embedding import FakeEmbeddingService
from adapters.fake_repository import FakeDocumentRepository
from application.triage_service import TriageService
from eval.run_eval import load_runbooks

ROOT = Path(__file__).resolve().parent


def build_service(real: bool, runbooks: Path) -> TriageService:
    if real:
        from adapters.openai_compatible import (
            OpenAICompatibleAnswerGenerator,
            OpenAICompatibleClaimVerifier,
            OpenAICompatibleEmbeddingService,
        )

        service = TriageService(
            OpenAICompatibleEmbeddingService(),
            FakeDocumentRepository(),
            generator=OpenAICompatibleAnswerGenerator(),
            verifier=OpenAICompatibleClaimVerifier(),
        )
    else:
        service = TriageService(FakeEmbeddingService(), FakeDocumentRepository())
    for doc in load_runbooks(runbooks):
        service.ingest(doc)
    return service


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="triage a question against the runbooks")
    ask.add_argument("question")
    ask.add_argument("--real", action="store_true", help="use TRIAGE_* adapters")
    ask.add_argument(
        "--runbooks",
        type=Path,
        default=ROOT / "examples" / "runbooks",
        help="folder with .md runbooks",
    )
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--min-score", type=float, default=0.2)
    args = parser.parse_args(argv)

    service = build_service(args.real, args.runbooks)
    result = service.ask(args.question, top_k=args.top_k, min_score=args.min_score)

    if not result.answer.is_grounded:
        print(result.answer.message)
        return 2
    if result.rejection_reason:
        print(result.rejection_reason)
        return 3
    if result.generated_text:
        print(result.generated_text)
        print()
    print("Evidence:")
    for citation in result.answer.citations:
        chunk = citation.chunk
        print(f"  [{chunk.chunk_id}] score {citation.score:.3f}")
        print(f"    {chunk.text.splitlines()[0][:100]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
