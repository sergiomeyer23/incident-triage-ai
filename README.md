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
- `application/` — the triage service that orchestrates ingestion and answering, and enforces the contract in code (below).
- `adapters/` — implementations of the ports: deterministic in-memory fakes (hashed bag-of-words embedding, brute-force cosine repository) and real adapters for any OpenAI-compatible API, standard library only.
- `eval/` — labeled evaluation cases and the harness that measures retrieval and refusal behavior.
- `tests/` — 23 tests covering chunking, embedding determinism, cosine similarity, repository behavior, the refusal path, the generator guardrails, and the eval harness itself.

The fakes are not placeholders for show. They make the whole pipeline testable offline, with zero API keys and fully reproducible results. The real adapters plug into the same ports when you want model quality instead of determinism.

## Reliability decisions

- **Grounded or refuse.** An answer either has citations above the score threshold or it is a refusal. There is no third state where the system improvises.
- **Traceable evidence.** Every chunk knows its source document and position, so any answer can be audited back to the exact runbook paragraph.
- **Determinism first.** Embeddings and ranking are deterministic, so a failing case can be reproduced exactly instead of shrugged off as model variance.
- **Validation at the boundary.** Empty chunks, empty queries, and invalid parameters fail fast in the domain constructors.
- **The model never decides whether it was grounded.** The generator is only called when evidence survived the threshold — no evidence, no model call, explicit refusal. And a generated answer that carries no valid citation marker is rejected and replaced by the refusal. Both rules are enforced in the application service and covered by tests, not left to prompt wording.

## Try it

Offline, on the deterministic fakes, against the example runbooks:

```bash
python -m cli ask "postgres primary unreachable, what do I check before promoting the replica?"
python -m cli ask "how do I request vacation days?"   # refuses, exit code 2
```

With real models through any OpenAI-compatible API (OpenAI, OpenRouter, a local server):

```bash
export TRIAGE_API_KEY=...
export TRIAGE_BASE_URL=https://api.openai.com/v1   # optional
export TRIAGE_EMBEDDING_MODEL=text-embedding-3-small  # optional
export TRIAGE_CHAT_MODEL=gpt-4o-mini               # optional
python -m cli ask "redis memory full, evictions spiking" --real
```

Point `--runbooks` at a folder of your own `.md` runbooks.

## Evaluation

`eval/cases.json` holds labeled cases: questions with an expected source document, and questions where the correct behavior is refusal. The harness measures retrieval hit rate, refusal accuracy, and false refusal rate, and writes `eval/REPORT.md`:

```bash
python -m eval.run_eval           # offline fakes: measures the pipeline contract
python -m eval.run_eval --real    # real adapters: measures model quality
```

Current offline numbers on the 19 labeled cases: retrieval hit rate 100%, refusal accuracy 100%, false refusals 0%. Those numbers verify the contract (chunking, threshold, refusal), not model quality — the report says so, and `--real` exists to get the honest model numbers.

## Run the tests

```bash
pip install pytest
python -m pytest
```

No other dependencies. Python 3.10+.

## Status

Working end to end: domain core, ports, deterministic fakes, real OpenAI-compatible embedding and answer adapters, CLI, and an evaluation harness with labeled cases. The reliability contract was fixed and tested before any model got a chance to break it, and the guardrails (no evidence, no model call; uncited answer, rejected) hold regardless of which model sits behind the ports.

Next, in order: a persistent repository adapter (the in-memory one re-ingests on every run), a larger labeled eval set from real incidents, and an HTTP surface if a team actually needs one.

## License

MIT. See [LICENSE](LICENSE).
