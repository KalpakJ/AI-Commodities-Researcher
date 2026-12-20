"""Text embeddings for report search, computed locally so ingest and search cost no API quota.

The default model is BAAI/bge-small-en-v1.5 through `fastembed` (ONNX on the CPU, no PyTorch):
384 dimensions, about 70 MB, downloaded once from Hugging Face into `GASDESK_EMBEDDING_CACHE`.
Passages and queries are embedded differently (bge prefixes queries with a retrieval
instruction), so the protocol has one method for each.

`HashEmbedder` is a deterministic bag-of-words stand-in with no model to download. Tests use
it; it only matches shared words, so search quality with it is keyword-level.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Protocol

if TYPE_CHECKING:
    from fastembed import TextEmbedding

DIMENSIONS: Final = 384  # the width of `report_chunks.embedding`; every model must match it
DEFAULT_MODEL: Final = "BAAI/bge-small-en-v1.5"
_WORD = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    @property
    def name(self) -> str:
        """Stored with each document, so search never mixes vectors from two models."""
        ...

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    """A local ONNX embedding model. The model loads on first use, not on construction."""

    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: str | None = None) -> None:
        self._model_name = model
        self._cache_dir = cache_dir
        self._model: TextEmbedding | None = None

    @property
    def name(self) -> str:
        return self._model_name

    def _load(self) -> TextEmbedding:
        if self._model is None:
            from fastembed import TextEmbedding  # slow import: only when embedding is needed

            self._model = TextEmbedding(self._model_name, cache_dir=self._cache_dir)
        return self._model

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._load().passage_embed(list(texts), batch_size=32)
        return [[float(x) for x in v] for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        (vector,) = self._load().query_embed([text])
        return [float(x) for x in vector]


class HashEmbedder:
    """Words hashed into DIMENSIONS buckets, L2-normalised. Deterministic and offline."""

    name = "hash-bow-384"

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in _WORD.findall(text.lower()):
            digest = hashlib.blake2b(word.encode(), digest_size=4).digest()
            vector[int.from_bytes(digest) % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:
            vector[0] = 1.0  # cosine distance is undefined for a zero vector
            return vector
        return [x / norm for x in vector]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def make_embedder(model: str, cache_dir: str | None = None) -> Embedder:
    """`hash` gives the offline HashEmbedder; any other name is a fastembed model."""
    if model == "hash":
        return HashEmbedder()
    return FastEmbedder(model, cache_dir)
