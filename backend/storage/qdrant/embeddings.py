from __future__ import annotations

from typing import Protocol

from langchain_openai import OpenAIEmbeddings
from qdrant_client import models

from app.core.config import settings


class DenseEmbeddingBackend(Protocol):
    """Protocol for dense text embedding providers."""

    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents into dense float vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query into a dense float vector."""
        ...


class SparseEmbeddingBackend(Protocol):
    """Protocol for sparse BM25 embedding providers."""

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        """Convert texts into Qdrant SparseVector objects."""
        ...


class OpenRouterDenseEmbedder:
    """Dense embedder using the configured OpenRouter embedding model."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        dimension: int | None = None,
    ) -> None:
        resolved_key = api_key or settings.OPENROUTER_API_KEY
        if not resolved_key:
            raise ValueError("OPENROUTER_API_KEY is required for dense embeddings.")

        self.model = model or settings.OPENROUTER_EMBEDDING_MODEL
        self.dimension = dimension or settings.EMBEDDING_DIMENSION
        self._client = OpenAIEmbeddings(
            model=self.model,
            api_key=resolved_key,
            base_url=base_url or settings.OPENROUTER_BASE_URL,
            check_embedding_ctx_length=False,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._client.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._client.embed_query(query)


class FastEmbedSparseBM25:
    """Local zero-cost BM25 sparse vector generator powered by fastembed."""

    def __init__(self, model_name: str = "Qdrant/bm25") -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=model_name)

    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        if not texts:
            return []
        return [
            models.SparseVector(
                indices=vec.indices.tolist(),
                values=vec.values.tolist(),
            )
            for vec in self._model.embed(texts)
        ]
