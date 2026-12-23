from adapters.claim_verifier import DeterministicClaimVerifier
from domain.models import DocumentChunk, ScoredChunk
from eval.run_eval import run_claim_cases

EVIDENCE = ScoredChunk(
    DocumentChunk(
        "db-failover#0",
        "db-failover",
        0,
        "Promote the replica to primary only after confirming "
        "replication lag is zero. Promoting with lag loses committed "
        "transactions.",
    ),
    0.9,
)


def test_claim_cases_all_correct():
    results, metrics = run_claim_cases()
    assert metrics["claim_cases"] == len(results) == 12
    # Supported answers are accepted, flipped/invented ones rejected,
    # even though every answer carries the correct citation marker.
    assert metrics["supported_accepted_rate"] == 1.0
    assert metrics["unsupported_rejected_rate"] == 1.0
    assert all(r.correct for r in results)


def test_verifier_accepts_supported_claim():
    verdict = DeterministicClaimVerifier().verify(
        "Promote the replica only after confirming replication lag "
        "is zero [db-failover#0].",
        [EVIDENCE],
    )
    assert verdict.supported


def test_verifier_rejects_flipped_condition_with_correct_citation():
    verdict = DeterministicClaimVerifier().verify(
        "Promote the replica even if replication lag is above zero "
        "[db-failover#0].",
        [EVIDENCE],
    )
    assert not verdict.supported


def test_verifier_rejects_uncited_sentence():
    verdict = DeterministicClaimVerifier().verify(
        "Promote the replica only after confirming replication lag "
        "is zero [db-failover#0]. Then delete the old primary.",
        [EVIDENCE],
    )
    assert not verdict.supported


def test_verifier_rejects_unknown_citation():
    verdict = DeterministicClaimVerifier().verify(
        "Promote the replica [other-doc#0].",
        [EVIDENCE],
    )
    assert not verdict.supported


def test_verifier_fails_closed_without_citations():
    verdict = DeterministicClaimVerifier().verify("Promote it.", [])
    assert not verdict.supported
