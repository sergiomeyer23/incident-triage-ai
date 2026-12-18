"""Deterministic, offline embedding: hashed bag-of-words ("hashing trick")."""
from __future__ import annotations

import hashlib
import math
import re

from domain.interfaces import AbstractEmbeddingService

_TOKEN = re.compile(r"[a-z0-9]+")

# Function words carry no incident signal; hashing them only adds noise
# collisions between unrelated texts.
_STOPWORDS = frozenset(
    "a an the and or of to in on for with without is are was were be been "
    "i you he she it we they what when where which who how why do does did "
    "can could should would if then than so as at by from into after before "
    "during my your our their this that these those there here not no yes".split()
)


class FakeEmbeddingService(AbstractEmbeddingService):
    def __init__(self, dimensions: int = 256) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        self._dim = dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self._dim
        for token in _TOKEN.findall(text.lower()):
            if token in _STOPWORDS:
                continue
            # md5 (not built-in hash(): that is salted per process -> non-deterministic)
            digest = hashlib.md5(token.encode()).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return tuple(vec)
        return tuple(v / norm for v in vec)
