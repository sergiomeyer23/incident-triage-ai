"""Real adapters for any OpenAI-compatible API (OpenAI, OpenRouter, local
servers like Ollama/LM Studio). Standard library only: no SDK dependency.

Configuration comes from the environment, never from code:
- TRIAGE_API_KEY    (required)
- TRIAGE_BASE_URL   (default https://api.openai.com/v1)
- TRIAGE_EMBEDDING_MODEL (default text-embedding-3-small)
- TRIAGE_CHAT_MODEL      (default gpt-4o-mini)
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Callable, Optional, Sequence

from domain.interfaces import AbstractAnswerGenerator, AbstractEmbeddingService
from domain.models import ScoredChunk

Transport = Callable[[str, dict, dict], dict]


def _urllib_transport(url: str, payload: dict, headers: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode())


class _OpenAICompatibleClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        transport: Optional[Transport] = None,
    ) -> None:
        self._api_key = api_key or os.environ.get("TRIAGE_API_KEY", "")
        if not self._api_key:
            raise ValueError(
                "TRIAGE_API_KEY is not set. Export it or use the fake adapters."
            )
        self._base_url = (
            base_url or os.environ.get("TRIAGE_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self._transport = transport or _urllib_transport

    def post(self, path: str, payload: dict) -> dict:
        return self._transport(
            f"{self._base_url}{path}",
            payload,
            {"Authorization": f"Bearer {self._api_key}"},
        )


class OpenAICompatibleEmbeddingService(AbstractEmbeddingService):
    def __init__(
        self,
        model: Optional[str] = None,
        client: Optional[_OpenAICompatibleClient] = None,
        **client_kwargs,
    ) -> None:
        self._model = model or os.environ.get(
            "TRIAGE_EMBEDDING_MODEL", "text-embedding-3-small"
        )
        self._client = client or _OpenAICompatibleClient(**client_kwargs)

    def embed(self, text: str) -> tuple[float, ...]:
        data = self._client.post(
            "/embeddings", {"model": self._model, "input": text}
        )
        return tuple(data["data"][0]["embedding"])


SYSTEM_PROMPT = (
    "You are an incident triage assistant. Answer ONLY from the runbook "
    "evidence provided. Every claim must end with a citation marker in the "
    "exact form [document_id#index], copied from the evidence. If the "
    "evidence does not answer the question, say so plainly and do not "
    "invent steps. Never cite a chunk that was not provided."
)


class OpenAICompatibleAnswerGenerator(AbstractAnswerGenerator):
    def __init__(
        self,
        model: Optional[str] = None,
        client: Optional[_OpenAICompatibleClient] = None,
        **client_kwargs,
    ) -> None:
        self._model = model or os.environ.get("TRIAGE_CHAT_MODEL", "gpt-4o-mini")
        self._client = client or _OpenAICompatibleClient(**client_kwargs)

    def generate(self, query_text: str, citations: Sequence[ScoredChunk]) -> str:
        if not citations:
            raise ValueError("generate() must never be called without citations")
        evidence = "\n\n".join(
            f"[{c.chunk.chunk_id}] (score {c.score:.3f})\n{c.chunk.text}"
            for c in citations
        )
        data = self._client.post(
            "/chat/completions",
            {
                "model": self._model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Evidence:\n{evidence}\n\nQuestion: {query_text}",
                    },
                ],
            },
        )
        return data["choices"][0]["message"]["content"].strip()
