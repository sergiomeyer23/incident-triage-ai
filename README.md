# incident-triage-ai

Incident triage grounded in runbook evidence. The system answers with citations from your runbooks, or it refuses and escalates to a human. It never guesses.

That one rule drives the whole design. In operations, a confident wrong answer is worse than no answer, so an ungrounded response is treated as a bug, not a fallback.

## How it works

1. A runbook is split into traceable chunks (`document_id#index`), each paragraph packed up to a size limit.
2. Chunks are embedded and stored behind a repository port.
3. A triage query is embedded and matched against the chunks by cosine similarity.
4. Hits below a minimum score are discarded. If nothing survives, the answer is an explicit refusal: *"No runbook evidence found. Escalate to a human; do not guess."* If evidence survives, the answer carries the scored citations that support it.

## Architecture

Hexagonal, deliberately boring:

- `domain/` — pure domain objects and ports. No framework, database, or model-API imports allowed here. `TriageAnswer` enforces the grounded-or-refuse rule in the type itself.
- `adapters/` — implementations of the ports. Right now these are deterministic in-memory fakes: a hashed bag-of-words embedding (the hashing trick, MD5-based so results are stable across processes) and a brute-force cosine repository with deterministic tie-breaking.
- `tests/` — 14 tests covering chunking, embedding determinism, cosine similarity, repository behavior, and the refusal path.

The fakes are not placeholders for show. They make the whole pipeline testable offline, with zero API keys and fully reproducible results, before any real model is plugged in.

## Reliability decisions

- **Grounded or refuse.** An answer either has citations above the score threshold or it is a refusal. There is no third state where the system improvises.
- **Traceable evidence.** Every chunk knows its source document and position, so any answer can be audited back to the exact runbook paragraph.
- **Determinism first.** Embeddings and ranking are deterministic, so a failing case can be reproduced exactly instead of shrugged off as model variance.
- **Validation at the boundary.** Empty chunks, empty queries, and invalid parameters fail fast in the domain constructors.

## Run the tests

```bash
pip install pytest
python -m pytest
```

No other dependencies. Python 3.10+.

## Status

Early foundation. What exists today is the domain core, the ports, the deterministic fakes, and the test suite. What does not exist yet, on purpose and in this order:

- A real embedding adapter behind the existing port
- An LLM answer layer constrained to the retrieved citations
- An evaluation harness with labeled incident cases, measuring groundedness and refusal correctness
- A CLI/API surface

The point of building it in this order: the reliability contract is fixed and tested before any model gets a chance to break it.

## License

MIT. See [LICENSE](LICENSE).
