from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from storage.neo4j.schemas import CommunitySummary, GraphNeighbor, GraphPathResult
from storage.qdrant.schemas import RetrievedChunk, SearchMode


class RetrievalStrategy(StrEnum):
    """High-level retrieval strategy selected manually or by the Intent Router."""

    AUTO = "auto"
    VECTOR_HYBRID = "vector_hybrid"
    MULTI_HOP = "multi_hop"
    TEMPORAL_DIFF = "temporal_diff"
    GLOBAL_SUMMARY = "global_summary"


class EvidenceSource(StrEnum):
    """Origin of a normalized evidence item."""

    QDRANT_CHUNK = "qdrant_chunk"
    NEO4J_NEIGHBOR = 'neo4j_neighbor'
    NEO4J_PATH = "neo4j_path"
    NEO4J_COMMUNITY = "neo4j_community"


class RBACContext(BaseModel):
    """Access-control policy enforced across Qdrant and Neo4j retrieval."""

    model_config = ConfigDict(extra="forbid")

    role: str | None = None
    user_roles: list[str] | None = None
    allowed_tickers: list[str] | None = None
    allowed_forms: list[str] | None = None
    allowed_sections: list[str] | None = None
    include_hypothetical_risks: bool = True


ROLE_POLICIES: dict[str, RBACContext] = {
    "admin": RBACContext(role="admin"),
    "public_analyst": RBACContext(role="public_analyst"),
    "nvda_analyst": RBACContext(
        role="nvda_analyst",
        allowed_tickers=["NVDA", "TSM"],
        allowed_forms=["10-K", "20-F", "8-K"],
    ),
    "risk_auditor": RBACContext(
        role="risk_auditor",
        allowed_sections=["risk_factors", "legal_proceedings"],
    ),
}


def resolve_rbac(role: str | None) -> RBACContext:
    """Resolve a user role string into an RBACContext (defaulting safely if unknown)."""
    if not role or not role.strip():
        return RBACContext()
    
    key = role.strip().lower()
    if key not in ROLE_POLICIES:
        raise ValueError(f"Unknown RBAC role: '{role}'.")

    return ROLE_POLICIES[key].model_copy(deep=True)


class RetrievalQuery(BaseModel):
    """Structured retrieval request passed into HybridRetriever."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    strategy: RetrievalStrategy = RetrievalStrategy.AUTO
    search_mode: SearchMode = SearchMode.HYBRID
    entity_names: list[str] = Field(default_factory=list)
    relation_type: str | None = None

    # Core metadata & temporal filters
    ticker: str | None = None
    form_type: str | None = None
    document_role: str | None = None
    canonical_section: str | None = None
    item: str | None = None
    chunk_type: str | None = None
    neo4j_node_id: str | None = None
    period_from: str | None = None
    period_to: str | None = None
    filing_from: str | None = None
    filing_to: str | None = None
    valid_at: str | None = None

    top_k: int = Field(default=6, ge=1, le=30)
    rerank: bool = True
    expand_graph: bool = True
    max_hops: int = Field(default=4, ge=1, le=5)
    rbac: RBACContext = Field(default_factory=RBACContext)


class EvidenceItem(BaseModel):
    """Normalized, provenance-backed evidence unit ready for grading and generation."""
    model_config = ConfigDict(extra="forbid")

    source: EvidenceSource
    score: float = 0.0
    text: str
    chunk_id: str | None = None
    chunk_key: str | None = None 
    ticker: str | None = None 
    form_type: str | None = None 
    period_of_report: str | None = None 
    valid_from: str | None = None 
    valid_to: str | None = None 
    entity_ids: list[str] = Field(default_factory=list)
    metadata: dict[str,Any] = Field(default_factory=dict)


class RetrievalBundle(BaseModel):
    """Complete evidence payload returned by HybridRetriever."""

    model_config = ConfigDict(extra="forbid")

    query: str
    strategy_used: RetrievalStrategy
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    graph_neighbors: list[GraphNeighbor] = Field(default_factory=list)
    graph_paths: list[GraphPathResult] = Field(default_factory=list)
    communities: list[CommunitySummary] = Field(default_factory=list)
    evidence_items: list[EvidenceItem] = Field(default_factory=list)
    reranked: bool = False




