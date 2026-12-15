from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings


class SearchMode(StrEnum):
    """Retrieval strategy selectable by the LangGraph agent."""

    HYBRID = "hybrid"
    SEMANTIC = "semantic"
    BM25 = "bm25"


@dataclass(frozen=True, slots=True)
class QdrantStoreConfig:
    """Configuration for local or remote Qdrant chunk storage."""

    collection_name: str = settings.QDRANT_COLLECTION
    local_path: str = settings.QDRANT_PATH
    use_local: bool = settings.QDRANT_USE_LOCAL
    create_payload_indexes: bool | None = None
    dense_vector_name: str = "dense"
    sparse_vector_name: str = "bm25"
    batch_size: int = 64
    timeout: int = 60


class QdrantUpsertReport(BaseModel):
    """Audit counts for incremental Qdrant chunk indexing."""

    model_config = ConfigDict(extra="forbid")

    total_chunks: int = 0
    embedded_and_upserted: int = 0
    payload_only_updated: int = 0
    skipped_unchanged: int = 0


class RetrievedChunk(BaseModel):
    """Search hit returned from Qdrant retrieval."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    score: float
    chunk_key: str
    ticker: str
    form_type: str
    canonical_section: str
    chunk_type: str
    text: str
    neo4j_node_ids: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
