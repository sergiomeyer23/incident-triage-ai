import pytest

from adapters.fake_embedding import FakeEmbeddingService
from adapters.fake_repository import FakeDocumentRepository
from application.triage_service import TriageService
from domain.interfaces import AbstractAnswerGenerator
from domain.models import RunbookDocument

RUNBOOK = RunbookDocument(
    "db-failover",
    "Database failover",
    "If the primary postgres database is unreachable, promote the replica "
    "only after replication lag is zero.",
)


class RecordingGenerator(AbstractAnswerGenerator):
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def generate(self, query_text, citations):
        self.calls += 1
        return self.reply


@pytest.fixture
def service_factory():
    def make(generator=None):
        service = TriageService(
            FakeEmbeddingService(), FakeDocumentRepository(), generator=generator
        )
        service.ingest(RUNBOOK)
        return service

    return make


def test_grounded_answer_cites_evidence(service_factory):
    gen = RecordingGenerator("Promote the replica [db-failover#0].")
    result = service_factory(gen).ask("postgres primary unreachable, promote replica?")
    assert result.is_grounded
    assert result.generated_text is not None
    assert gen.calls == 1


def test_no_evidence_refuses_without_calling_generator(service_factory):
    gen = RecordingGenerator("anything")
    result = service_factory(gen).ask("how do I request vacation days?")
    assert not result.is_grounded
    assert result.generated_text is None
    assert gen.calls == 0  # the model is never invoked without evidence


def test_uncited_generation_is_rejected(service_factory):
    gen = RecordingGenerator("Just restart everything, trust me.")
    result = service_factory(gen).ask("postgres primary unreachable, promote replica?")
    assert not result.is_grounded
    assert result.generated_text is None
    assert result.rejection_reason is not None


def test_without_generator_returns_citations_only(service_factory):
    result = service_factory().ask("postgres primary unreachable, promote replica?")
    assert result.is_grounded
    assert result.generated_text is None
    assert result.answer.citations[0].chunk.document_id == "db-failover"


def test_unsupported_claim_is_rejected_even_with_valid_citation():
    from adapters.claim_verifier import DeterministicClaimVerifier

    gen = RecordingGenerator(
        "Promote the replica even if replication lag is above zero "
        "[db-failover#0]."
    )
    service = TriageService(
        FakeEmbeddingService(),
        FakeDocumentRepository(),
        generator=gen,
        verifier=DeterministicClaimVerifier(),
    )
    service.ingest(RUNBOOK)
    result = service.ask("postgres primary unreachable, promote replica?")
    assert not result.is_grounded
    assert result.generated_text is None
    assert "do not match" in result.rejection_reason


@pytest.mark.parametrize(
    "reply",
    [
        "Check the replica [db-failover#0]. Another detail [other#42].",
        "Another detail [other#42]. Check the replica [db-failover#0].",
        "Check the replica [db-failover#0]. Another detail [db-failover#42].",
    ],
)
def test_unknown_citation_rejects_mixed_generation(service_factory, reply):
    gen = RecordingGenerator(reply)
    result = service_factory(gen).ask("postgres primary unreachable, promote replica?")
    assert gen.calls == 1
    assert not result.is_grounded
    assert result.generated_text is None
    assert result.rejection_reason is not None


@pytest.mark.parametrize(
    "reply, expected_grounded",
    [
        ("Promote the replica [db-failover#0].", True),
        ("Check lag [db-failover#0]. Promote the replica [db-failover#0].", True),
        ("[Optional note] Check the replica [db-failover#0].", True),
        ("Another detail [other#42].", False),
        ("No citation.", False),
    ],
)
def test_marker_membership_controls(service_factory, reply, expected_grounded):
    gen = RecordingGenerator(reply)
    result = service_factory(gen).ask("postgres primary unreachable, promote replica?")
    assert gen.calls == 1
    assert result.is_grounded is expected_grounded
    assert (result.generated_text is not None) is expected_grounded


def test_multiple_distinct_retrieved_markers_are_accepted():
    gen = RecordingGenerator("Check both runbooks [db-failover#0] [db-replica#0].")
    service = TriageService(FakeEmbeddingService(), FakeDocumentRepository(), gen)
    service.ingest(RUNBOOK)
    service.ingest(RunbookDocument("db-replica", RUNBOOK.title, RUNBOOK.body))
    result = service.ask("postgres primary unreachable, promote replica?")
    assert {c.chunk.chunk_id for c in result.answer.citations} == {
        "db-failover#0", "db-replica#0"
    }
    assert gen.calls == 1
    assert result.is_grounded
    assert result.generated_text == gen.reply


def test_exact_nonstandard_retrieved_id_still_accepted():
    gen = RecordingGenerator("Check the replica [db[failover#0].")
    service = TriageService(FakeEmbeddingService(), FakeDocumentRepository(), gen)
    service.ingest(RunbookDocument("db[failover", RUNBOOK.title, RUNBOOK.body))
    result = service.ask("postgres primary unreachable, promote replica?")
    assert gen.calls == 1
    assert result.is_grounded
    assert result.generated_text == gen.reply


def test_mixed_markers_rejected_before_claim_verification():
    from unittest.mock import Mock

    verifier = Mock()
    generator = RecordingGenerator("Check lag [db-failover#0] [other#42].")
    service = TriageService(
        FakeEmbeddingService(), FakeDocumentRepository(), generator, verifier=verifier
    )
    service.ingest(RUNBOOK)
    result = service.ask("postgres primary unreachable, promote replica?")
    verifier.verify.assert_not_called()
    assert not result.is_grounded
    assert result.generated_text is None
    assert "unretrieved" in result.rejection_reason
