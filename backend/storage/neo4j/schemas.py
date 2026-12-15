from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True, slots=True)
class Neo4jStoreConfig:
    """Configuration for Neo4j AuraDB graph writes and bounded agent queries."""

    database: str | None = None
    batch_size: int = 200
    max_allowed_hops: int = 5


class Neo4jUpsertReport(BaseModel):
    """Audit counts for idempotent Neo4j corpus ingestion."""

    model_config = ConfigDict(extra="forbid")

    entities_upserted: int = 0
    relations_upserted: int = 0
    decision_traces_upserted: int = 0
    communities_upserted: int = 0


class CommunitySummary(BaseModel):
    """Pre-computed graph community node and summary for global queries."""

    model_config = ConfigDict(extra="forbid")

    community_id: str
    title: str
    summary: str
    member_entity_ids: list[str] = Field(default_factory=list)
    member_names: list[str] = Field(default_factory=list)
    size: int = Field(ge=0)


class EntitySeed(BaseModel):
    """Canonical entity candidate returned by find_entity_seeds()."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str
    canonical_name: str
    entity_type: str
    aliases: list[str] = Field(default_factory=list)
    description: str = ""


class GraphNeighbor(BaseModel):
    """1-hop relationship with temporal bounds and verbatim provenance."""

    model_config = ConfigDict(extra="forbid")

    direction: str
    relation_type: str
    neighbor_id: str
    neighbor_name: str
    neighbor_type: str
    epistemic_status: str
    valid_from: str | None = None
    valid_to: str | None = None
    provenance_quote: str = ""
    chunk_id: str = ""
    confidence: float = 0.0
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphPathResult(BaseModel):
    """Bounded shortest path between two Neo4j entities."""

    model_config = ConfigDict(extra="forbid")

    node_ids: list[str] = Field(default_factory=list)
    node_names: list[str] = Field(default_factory=list)
    relation_types: list[str] = Field(default_factory=list)
    provenance_quotes: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)