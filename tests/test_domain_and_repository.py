import dataclasses

import pytest

from adapters.fake_embedding import FakeEmbeddingService
from adapters.fake_repository import FakeDocumentRepository, cosine_similarity
from domain.interfaces import AbstractDocumentRepository, AbstractEmbeddingService
from domain.models import RunbookDocument, ScoredChunk, TriageAnswer, TriageQuery

DB_RUNBOOK = RunbookDocument(
    "db-failover", "Database failover",
    "If the primary postgres database is unreachable, promote the replica.\n\n"
    "Verify replication lag is zero before promoting the replica database.",
)
CACHE_RUNBOOK = RunbookDocument(
    "redis-evict", "Redis eviction",
    "When redis memory is full, flush stale cache keys and raise maxmemory.",
)


def ingest(repo, emb, *docs):
    for doc in docs:
        chunks = [dataclasses.replace(c, embedding=emb.embed(c.text)) for c in doc.split(120)]
        repo.add(doc, chunks)


@pytest.fixture
def emb():
    return FakeEmbeddingService()


@pytest.fixture
def repo(emb):
    r = FakeDocumentRepository()
    ingest(r, emb, DB_RUNBOOK, CACHE_RUNBOOK)
    return r


# --- ports / adapters ---
def test_fakes_satisfy_ports(emb, repo):
    assert isinstance(emb, AbstractEmbeddingService)
    assert isinstance(repo, AbstractDocumentRepository)


# --- embedding ---
def test_embedding_is_deterministic_and_normalised(emb):
    a, b = emb.embed("Postgres down"), emb.embed("Postgres down")
    assert a == b
    assert sum(x * x for x in a) == pytest.approx(1.0)


def test_embedding_ignores_case_and_punctuation(emb):
    assert emb.embed("Redis, FULL!") == emb.embed("redis full")


def test_empty_text_gives_zero_vector(emb):
    assert set(emb.embed("")) == {0.0}


# --- cosine ---
def test_cosine_basics():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])


# --- domain ---
def test_split_produces_traceable_chunks():
    chunks = DB_RUNBOOK.split(max_chars=80)
    assert len(chunks) == 2
    assert [c.chunk_id for c in chunks] == ["db-failover#0", "db-failover#1"]


def test_domain_rejects_invalid_input():
    with pytest.raises(ValueError):
        TriageQuery("   ")
    with pytest.raises(ValueError):
        TriageQuery("x", top_k=0)
    with pytest.raises(ValueError):
        RunbookDocument("", "t", "b")


# --- retrieval ---
def test_search_ranks_relevant_runbook_first(emb, repo):
    hits = repo.search(emb.embed("postgres database unreachable"), top_k=3)
    assert hits[0].chunk.document_id == "db-failover"
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_search_respects_top_k(emb, repo):
    assert len(repo.search(emb.embed("database"), top_k=1)) == 1


def test_readding_document_replaces_chunks(emb, repo):
    ingest(repo, emb, DB_RUNBOOK)
    ids = [h.chunk.chunk_id for h in repo.search(emb.embed("database"), top_k=50)]
    assert len(ids) == len(set(ids))


def test_get_document(repo):
    assert repo.get("redis-evict") == CACHE_RUNBOOK
    assert repo.get("missing") is None


# --- anti-hallucination ---
def test_answer_is_grounded_with_citations(emb, repo):
    q = TriageQuery("postgres database unreachable promote replica")
    ans = TriageAnswer.from_hits(q, repo.search(emb.embed(q.text), q.top_k))
    assert ans.is_grounded and ans.message is None
    assert ans.citations[0].chunk.document_id == "db-failover"


def test_unrelated_query_refuses_instead_of_guessing(emb, repo):
    q = TriageQuery("quarterly marketing budget spreadsheet")
    ans = TriageAnswer.from_hits(q, repo.search(emb.embed(q.text), q.top_k))
    assert not ans.is_grounded
    assert "Escalate" in ans.message


def test_below_threshold_hits_are_dropped():
    q = TriageQuery("x", min_score=0.5)
    ans = TriageAnswer.from_hits(q, [ScoredChunk(DB_RUNBOOK.split()[0], 0.4)])
    assert not ans.is_grounded
