from __future__ import annotations

from typing import Any, cast

import pytest

from retrieval import reranker as reranker_mod
from retrieval.reranker import NoOpReranker, OpenRouterVoyageReranker, RerankHit
from retrieval.retriever import HybridRetriever, deduplicate_neighbors
from retrieval.schemas import (
    EvidenceSource,
    RBACContext,
    RetrievalQuery,
    RetrievalStrategy,
    resolve_rbac,
)
from storage.neo4j.schemas import (
    CommunitySummary,
    EntitySeed,
    GraphNeighbor,
    GraphPathResult,
)
from storage.neo4j.store import Neo4jGraphStore
from storage.qdrant.schemas import RetrievedChunk, SearchMode
from storage.qdrant.store import QdrantChunkStore


def _chunk(
    chunk_id: str,
    ticker: str,
    text: str,
    *,
    score: float = 0.5,
    form_type: str = "10-K",
    section: str = "business_overview",
    period: str = "2025-01-26",
    node_ids: list[str] | None = None,
    access_roles: list[str] | None = None,
) -> RetrievedChunk:
    payload: dict[str, Any] = {"period_of_report": period}
    if access_roles is not None:
        payload["access_roles"] = access_roles
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        chunk_key=f"{ticker.lower()}_key_{chunk_id}",
        ticker=ticker,
        form_type=form_type,
        canonical_section=section,
        chunk_type="text",
        text=text,
        neo4j_node_ids=node_ids or [],
        payload=payload,
    )


class FakeQdrantStore:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.by_id = {c.chunk_id: c for c in chunks}
        self.search_calls: list[dict[str, Any]] = []
        self.get_by_id_calls: list[list[str]] = []

    def search(self, **kwargs: Any) -> list[RetrievedChunk]:
        self.search_calls.append(kwargs)
        ticker = kwargs.get("ticker")
        tickers = set(kwargs["tickers"]) if kwargs.get("tickers") else None
        form_type = kwargs.get("form_type")
        form_types = set(kwargs["form_types"]) if kwargs.get("form_types") else None
        section = kwargs.get("canonical_section")
        sections = set(kwargs["canonical_sections"]) if kwargs.get("canonical_sections") else None

        hits: list[RetrievedChunk] = []
        for chunk in self.by_id.values():
            if ticker and chunk.ticker != ticker:
                continue
            if tickers and chunk.ticker not in tickers:
                continue
            if form_type and chunk.form_type != form_type:
                continue
            if form_types and chunk.form_type not in form_types:
                continue
            if section and chunk.canonical_section != section:
                continue
            if sections and chunk.canonical_section not in sections:
                continue
            hits.append(chunk)
        return hits[: kwargs.get("limit", 10)]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[RetrievedChunk]:
        self.get_by_id_calls.append(list(chunk_ids))
        return [self.by_id[cid] for cid in chunk_ids if cid in self.by_id]


class FakeNeo4jStore:
    def __init__(
        self,
        *,
        seeds: dict[str, list[EntitySeed]] | None = None,
        neighbors: dict[str, list[GraphNeighbor]] | None = None,
        paths: dict[tuple[str, str], GraphPathResult] | None = None,
        communities: list[CommunitySummary] | None = None,
    ) -> None:
        self.seeds = seeds or {}
        self.neighbors = neighbors or {}
        self.paths = paths or {}
        self.communities = communities or []
        self.neighbor_calls: list[dict[str, Any]] = []

    def find_entity_seeds(self, query: str, limit: int = 5) -> list[EntitySeed]:
        return self.seeds.get(query, [])[:limit]

    def get_1hop_neighbors(self, **kwargs: Any) -> list[GraphNeighbor]:
        self.neighbor_calls.append(kwargs)
        eid = kwargs["entity_id"]
        items = self.neighbors.get(eid, [])
        if not kwargs.get("include_hypothetical", True):
            items = [n for n in items if n.epistemic_status != "HYPOTHETICAL"]
        return items[: kwargs.get("limit", 15)]

    def find_shortest_path(
        self,
        source_entity_id: str,
        target_entity_id: str,
        max_hops: int = 4,
    ) -> GraphPathResult | None:
        return self.paths.get((source_entity_id, target_entity_id))

    def get_community_summary(
        self,
        entity_id: str | None = None,
        limit: int = 5,
    ) -> list[CommunitySummary]:
        if entity_id:
            return [c for c in self.communities if entity_id in c.member_entity_ids][:limit]
        return self.communities[:limit]


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[RerankHit]:
        self.calls.append((query, len(documents), top_n))
        # Reverse document order to prove reranker ordering overrides initial score
        indices = list(reversed(range(len(documents))))[:top_n]
        return [RerankHit(index=i, score=0.99 - pos * 0.1) for pos, i in enumerate(indices)]


def test_reranker_noop_and_openrouter_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    noop = NoOpReranker()
    assert noop.rerank("q", ["a", "b", "c"], top_n=2) == [
        RerankHit(index=0, score=1.0),
        RerankHit(index=1, score=0.5),
    ]
    assert noop.rerank("q", [], top_n=2) == []
    assert noop.rerank("q", ["a"], top_n=0) == []

    class _FakeResp:
        def __init__(self, payload: dict[str, Any], should_fail: bool = False) -> None:
            self._payload = payload
            self._should_fail = should_fail

        def raise_for_status(self) -> None:
            if self._should_fail:
                raise RuntimeError("503 Service Unavailable")

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeHttpxClient:
        should_fail = False

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> _FakeHttpxClient:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def post(self, *_args: Any, **_kwargs: Any) -> _FakeResp:
            if self.should_fail:
                return _FakeResp({}, should_fail=True)
            return _FakeResp(
                {
                    "results": [
                        {"index": 1, "relevance_score": 0.92},
                        {"index": 99, "relevance_score": 0.80},  # out-of-range ignored
                        {"index": 0, "relevance_score": 0.41},
                    ]
                }
            )

    monkeypatch.setattr(reranker_mod.httpx, "Client", _FakeHttpxClient)
    rr = OpenRouterVoyageReranker(model="voyageai/rerank-2.5-lite", api_key="test-key")

    hits = rr.rerank("supply chain", ["doc0", "doc1"], top_n=2)
    assert hits == [RerankHit(index=1, score=0.92), RerankHit(index=0, score=0.41)]

    _FakeHttpxClient.should_fail = True
    fallback_hits = rr.rerank("supply chain", ["doc0", "doc1"], top_n=2)
    assert fallback_hits == [RerankHit(index=0, score=1.0), RerankHit(index=1, score=0.5)]


def test_resolve_rbac_policies_and_unknown_role() -> None:
    unrestricted = resolve_rbac(None)
    assert unrestricted.allowed_tickers is None

    nvda = resolve_rbac("NVDA_Analyst")
    assert nvda.allowed_tickers == ["NVDA", "TSM"]
    assert nvda.allowed_forms == ["10-K", "20-F", "8-K"]

    # Mutating returned copy must not affect shared policy
    assert nvda.allowed_tickers is not None
    nvda.allowed_tickers.append("INTC")
    assert resolve_rbac("nvda_analyst").allowed_tickers == ["NVDA", "TSM"]

    auditor = resolve_rbac("risk_auditor")
    assert auditor.allowed_sections == ["risk_factors", "legal_proceedings"]

    with pytest.raises(ValueError, match="Unknown RBAC role"):
        resolve_rbac("unknown_role")


def test_deduplicate_neighbors_keeps_best_and_merges_chunks() -> None:
    older_low = GraphNeighbor(
        direction="OUT",
        relation_type="SUPPLIES_TO",
        neighbor_id="ent-nvda",
        neighbor_name="NVIDIA",
        neighbor_type="Company",
        epistemic_status="ASSERTED",
        valid_from="2023-01-01",
        chunk_id="c-old",
        confidence=0.80,
    )
    newer_high = GraphNeighbor(
        direction="OUT",
        relation_type="SUPPLIES_TO",
        neighbor_id="ent-nvda",
        neighbor_name="NVIDIA",
        neighbor_type="Company",
        epistemic_status="ASSERTED",
        valid_from="2025-01-01",
        chunk_id="c-new",
        confidence=0.95,
    )
    distinct = GraphNeighbor(
        direction="OUT",
        relation_type="PARTNERS_WITH",
        neighbor_id="ent-nvda",
        neighbor_name="NVIDIA",
        neighbor_type="Company",
        epistemic_status="ASSERTED",
        chunk_id="c-partner",
        confidence=0.88,
    )

    deduped = deduplicate_neighbors([older_low, newer_high, distinct])
    assert len(deduped) == 2
    assert deduped[0].chunk_id == "c-new"
    assert deduped[0].properties["also_chunk_ids"] == ["c-new", "c-old"]
    assert deduped[1].relation_type == "PARTNERS_WITH"


def test_hybrid_retriever_vector_rerank_and_1hop_expansion() -> None:
    c1 = _chunk("c1", "TSM", "TSMC 3nm fabs", score=0.8, node_ids=["ent-tsm"])
    c2 = _chunk("c2", "NVDA", "NVIDIA Blackwell CoWoS", score=0.4, node_ids=["ent-nvda"])
    qdrant = FakeQdrantStore([c1, c2])
    neo4j = FakeNeo4jStore(
        neighbors={
            "ent-tsm": [
                GraphNeighbor(
                    direction="OUT",
                    relation_type="SUPPLIES_TO",
                    neighbor_id="ent-nvda",
                    neighbor_name="NVIDIA",
                    neighbor_type="Company",
                    epistemic_status="ASSERTED",
                    chunk_id="c1",
                    confidence=0.95,
                    provenance_quote="TSMC manufactures Blackwell GPUs.",
                )
            ]
        }
    )
    reranker = FakeReranker()
    retriever = HybridRetriever(
        cast(QdrantChunkStore, qdrant),
        cast(Neo4jGraphStore, neo4j),
        reranker=reranker,
    )

    bundle = retriever.retrieve(
        RetrievalQuery(query="Blackwell supply", top_k=2, rerank=True)
    )

    assert bundle.strategy_used == RetrievalStrategy.VECTOR_HYBRID
    assert qdrant.search_calls[0]["limit"] == 6  # top_k * 3 for rerank
    assert bundle.reranked is True
    assert [c.chunk_id for c in bundle.chunks] == ["c2", "c1"]
    assert bundle.chunks[0].score == 0.99
    assert len(bundle.graph_neighbors) == 1
    assert {e.source for e in bundle.evidence_items} == {
        EvidenceSource.QDRANT_CHUNK,
        EvidenceSource.NEO4J_NEIGHBOR,
    }


def test_hybrid_retriever_rbac_prefilter_and_neo4j_postfilter() -> None:
    c_nvda = _chunk("c-nvda", "NVDA", "NVIDIA risk text", section="risk_factors")
    c_msft = _chunk("c-msft", "MSFT", "Microsoft Azure text", section="risk_factors")
    c_exec = _chunk(
        "c-exec",
        "NVDA",
        "Restricted exec memo",
        section="risk_factors",
        access_roles=["exec_only"],
    )
    qdrant = FakeQdrantStore([c_nvda, c_msft, c_exec])
    neo4j = FakeNeo4jStore(
        seeds={"NVIDIA": [EntitySeed(entity_id="ent-nvda", canonical_name="NVIDIA", entity_type="Company")]},
        neighbors={
            "ent-nvda": [
                GraphNeighbor(
                    direction="IN",
                    relation_type="SUPPLIES_TO",
                    neighbor_id="ent-tsm",
                    neighbor_name="TSMC",
                    neighbor_type="Company",
                    epistemic_status="ASSERTED",
                    chunk_id="c-nvda",
                    confidence=0.9,
                ),
                GraphNeighbor(
                    direction="OUT",
                    relation_type="COMPETES_WITH",
                    neighbor_id="ent-msft",
                    neighbor_name="Microsoft",
                    neighbor_type="Company",
                    epistemic_status="ASSERTED",
                    chunk_id="c-msft",
                    confidence=0.85,
                ),
            ]
        },
    )
    retriever = HybridRetriever(cast(QdrantChunkStore, qdrant), cast(Neo4jGraphStore, neo4j))

    rbac = resolve_rbac("nvda_analyst").model_copy(update={"user_roles": ["analyst"]})

    # 1) Explicit disallowed ticker is blocked BEFORE hitting Qdrant
    blocked = retriever.retrieve(
        RetrievalQuery(query="Azure capex", ticker="MSFT", rbac=rbac)
    )
    assert blocked.chunks == []
    assert len(qdrant.search_calls) == 0

    # 2) Unspecified ticker injects MatchAny tickers + filters exec_only + filters MSFT Neo4j edge
    allowed = retriever.retrieve(
        RetrievalQuery(
            query="NVIDIA suppliers",
            entity_names=["NVIDIA"],
            search_mode=SearchMode.HYBRID,
            rbac=rbac,
        )
    )
    assert qdrant.search_calls[0]["tickers"] == ["NVDA", "TSM"]
    assert qdrant.search_calls[0]["form_types"] == ["10-K", "20-F", "8-K"]
    assert [c.chunk_id for c in allowed.chunks] == ["c-nvda"]
    assert [nb.neighbor_id for nb in allowed.graph_neighbors] == ["ent-tsm"]


def test_hybrid_retriever_multihop_temporal_and_global_summary() -> None:
    c_old = _chunk("c-old", "NVDA", "Older filing chunk", period="2024-01-28")
    c_new = _chunk("c-new", "NVDA", "Newer filing chunk", period="2025-01-26")
    c_hop = _chunk("c-hop", "TSM", "Hydrated supply chain chunk", period="2025-03-31")
    c_bad = _chunk("c-bad", "MSFT", "Forbidden MSFT chunk", period="2025-06-30")

    qdrant = FakeQdrantStore([c_old, c_new, c_hop, c_bad])
    neo4j = FakeNeo4jStore(
        seeds={
            "TSMC": [EntitySeed(entity_id="ent-tsm", canonical_name="TSMC", entity_type="Company")],
            "NVIDIA": [EntitySeed(entity_id="ent-nvda", canonical_name="NVIDIA", entity_type="Company")],
        },
        paths={
            ("ent-tsm", "ent-nvda"): GraphPathResult(
                node_ids=["ent-tsm", "ent-nvda"],
                node_names=["TSMC", "NVIDIA"],
                relation_types=["SUPPLIES_TO"],
                provenance_quotes=["TSMC wafers feed NVIDIA GPUs."],
                chunk_ids=["c-hop"],
            )
        },
        communities=[
            CommunitySummary(
                community_id="comm-1",
                title="AI Chip Foundry Cluster",
                summary="TSMC and NVIDIA advanced packaging ecosystem.",
                member_entity_ids=["ent-tsm", "ent-nvda"],
                member_names=["TSMC", "NVIDIA"],
                size=2,
            )
        ],
    )
    retriever = HybridRetriever(cast(QdrantChunkStore, qdrant), cast(Neo4jGraphStore, neo4j))

    # MULTI_HOP: path + hydrated chunk (without duplicating existing chunks)
    hop_bundle = retriever.retrieve(
        RetrievalQuery(
            query="How does TSMC connect to NVIDIA?",
            strategy=RetrievalStrategy.MULTI_HOP,
            entity_names=["TSMC", "NVIDIA"],
            rbac=RBACContext(allowed_tickers=["TSM", "NVDA"]),
        )
    )
    assert len(hop_bundle.graph_paths) == 1
    assert any(c.chunk_id == "c-hop" for c in hop_bundle.chunks)
    assert any(e.source == EvidenceSource.NEO4J_PATH for e in hop_bundle.evidence_items)

    # TEMPORAL_DIFF: newest period first
    diff_bundle = retriever.retrieve(
        RetrievalQuery(
            query="Compare NVDA 2024 vs 2025",
            strategy=RetrievalStrategy.TEMPORAL_DIFF,
            ticker="NVDA",
        )
    )
    assert [c.chunk_id for c in diff_bundle.chunks[:2]] == ["c-new", "c-old"]

    # GLOBAL_SUMMARY: community summary items
    comm_bundle = retriever.retrieve(
        RetrievalQuery(
            query="Summarize semiconductor cluster",
            strategy=RetrievalStrategy.GLOBAL_SUMMARY,
            entity_names=["TSMC"],
        )
    )
    assert len(comm_bundle.communities) == 1
    assert comm_bundle.evidence_items[-1].source == EvidenceSource.NEO4J_COMMUNITY

    # Qdrant-only mode when neo4j_store is None
    qdrant_only = HybridRetriever(cast(QdrantChunkStore, qdrant), neo4j_store=None)
    solo = qdrant_only.retrieve(RetrievalQuery(query="NVDA only"))
    assert len(solo.chunks) > 0
    assert solo.graph_neighbors == []