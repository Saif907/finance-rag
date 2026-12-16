from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RerankHit:
    """Single reranked candidate index and relevance score."""

    index: int
    score: float


class RerankerBackend(Protocol):
    """Protocol for cross-encoder / API document rerankers."""

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[RerankHit]:
        """Return candidate indices ordered by descending relevance."""
        ...


class NoOpReranker:
    """Zero-cost fallback preserving original Qdrant RRF ranking."""

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[RerankHit]:
        limit = min(len(documents), max(0, top_n))
        return [RerankHit(index=i, score=1.0 / (i + 1)) for i in range(limit)]


class OpenRouterVoyageReranker:
    """Reranker calling OpenRouter's /api/v1/rerank endpoint (voyageai/rerank-2.5-lite)."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        resolved_key = api_key or settings.OPENROUTER_API_KEY
        if not resolved_key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouterVoyageReranker.")

        self.model = model or settings.OPENROUTER_RERANK_MODEL
        self.api_key = resolved_key
        self.endpoint = (base_url or settings.OPENROUTER_BASE_URL).rstrip("/") + "/rerank"
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int,
    ) -> list[RerankHit]:

        if not documents or top_n <= 0:
            return []
        
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(self.endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()

            results = data.get("results") or []
            hits = [
                RerankHit(
                    index=int(item["index"]),
                    score=float(item.get("relevance_score",0.0))
                )
                for item in results
                if 0 <= int(item['index']) < len(documents)
            ]
            logger.info(
                "Reranked %d -> %d chunks via %s.",
                len(documents),
                len(hits),
                self.model,
            )
            return hits
            
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reranker failed (%s); falling back to RRF order.", exc)
            return NoOpReranker().rerank(query, documents, top_n)
