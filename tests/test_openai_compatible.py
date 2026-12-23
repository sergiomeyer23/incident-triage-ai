import pytest

from adapters.openai_compatible import (
    OpenAICompatibleAnswerGenerator,
    OpenAICompatibleEmbeddingService,
    _OpenAICompatibleClient,
)
from domain.models import DocumentChunk, ScoredChunk


def fake_transport_factory(response, captured):
    def transport(url, payload, headers):
        captured.update(url=url, payload=payload, headers=headers)
        return response

    return transport


def test_embedding_adapter_parses_response():
    captured = {}
    client = _OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        transport=fake_transport_factory(
            {"data": [{"embedding": [0.1, 0.2, 0.3]}]}, captured
        ),
    )
    service = OpenAICompatibleEmbeddingService(model="emb-model", client=client)
    assert service.embed("hello") == (0.1, 0.2, 0.3)
    assert captured["url"] == "https://example.test/v1/embeddings"
    assert captured["payload"] == {"model": "emb-model", "input": "hello"}
    assert captured["headers"]["Authorization"] == "Bearer test-key"


def test_generator_sends_evidence_and_parses_reply():
    captured = {}
    client = _OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        transport=fake_transport_factory(
            {"choices": [{"message": {"content": "Promote it [db-failover#0]."}}]},
            captured,
        ),
    )
    generator = OpenAICompatibleAnswerGenerator(model="chat-model", client=client)
    citation = ScoredChunk(
        DocumentChunk("db-failover#0", "db-failover", 0, "Promote the replica."), 0.9
    )
    assert generator.generate("postgres down?", [citation]) == "Promote it [db-failover#0]."
    user_message = captured["payload"]["messages"][1]["content"]
    assert "[db-failover#0]" in user_message
    assert captured["payload"]["temperature"] == 0


def test_generator_refuses_empty_citations():
    client = _OpenAICompatibleClient(
        api_key="test-key", transport=lambda *a: {"choices": []}
    )
    generator = OpenAICompatibleAnswerGenerator(client=client)
    with pytest.raises(ValueError):
        generator.generate("anything", [])


def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.delenv("TRIAGE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        _OpenAICompatibleClient()


def test_claim_verifier_judge_parses_verdict():
    from adapters.openai_compatible import OpenAICompatibleClaimVerifier

    captured = {}
    client = _OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        transport=fake_transport_factory(
            {"choices": [{"message": {"content":
                '{"supported": false, "reason": "condition flipped"}'}}]},
            captured,
        ),
    )
    verifier = OpenAICompatibleClaimVerifier(model="judge-model", client=client)
    citation = ScoredChunk(
        DocumentChunk("db-failover#0", "db-failover", 0,
                      "Promote only after lag is zero."),
        0.9,
    )
    verdict = verifier.verify(
        "Promote even if lag is above zero [db-failover#0].", [citation]
    )
    assert not verdict.supported
    assert verdict.reason == "condition flipped"
    assert captured["payload"]["temperature"] == 0


def test_claim_verifier_judge_fails_closed_on_garbage():
    from adapters.openai_compatible import OpenAICompatibleClaimVerifier

    client = _OpenAICompatibleClient(
        api_key="test-key",
        base_url="https://example.test/v1",
        transport=fake_transport_factory(
            {"choices": [{"message": {"content": "looks fine to me"}}]}, {}
        ),
    )
    verifier = OpenAICompatibleClaimVerifier(client=client)
    citation = ScoredChunk(
        DocumentChunk("db-failover#0", "db-failover", 0, "Promote it."), 0.9
    )
    verdict = verifier.verify("Promote it [db-failover#0].", [citation])
    assert not verdict.supported
    assert "failing closed" in verdict.reason
