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
