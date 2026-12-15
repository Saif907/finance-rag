from __future__ import annotations

import json
from typing import Any

import pytest

from extraction.entity_resolver import (
    AliasMergeDecision,
    ResolvedEntity,
    ResolvedGraphCorpus,
    ResolvedRelation,
    build_entity_id,
)
from extraction.schemas import CoreRelationType, EntityType, EpistemicStatus
from storage.neo4j import (
    CommunitySummary,
    Neo4jGraphStore,
    Neo4jStoreConfig,
    build_networkx_graph,
    detect_and_summarize_communities,
)


class FakeResult:
    def __init__(self, records: list[dict[str, Any]] | None = None) -> None:
        self._records = records or []

    def __iter__(self):
        return iter(self._records)

    def consume(self) -> None:
        return None


class FakeSession:
    def __init__(self, driver: FakeDriver, database: str | None) -> None:
        self.driver = driver
        self.database = database

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def run(self, query: str, params: dict[str, Any] | None = None) -> FakeResult:
        self.driver.executed.append((self.database, query, dict(params or {})))
        if self.driver.read_responder is not None:
            return FakeResult(self.driver.read_responder(query, dict(params or {})))
        return FakeResult()


class FakeDriver:
    def __init__(self, read_responder=None) -> None:
        self.executed: list[tuple[str | None, str, dict[str, Any]]] = []
        self.read_responder = read_responder

    def session(self, database: str | None = None) -> FakeSession:
        return FakeSession(self, database)


def _sample_corpus() -> ResolvedGraphCorpus:
    tsmc_id = build_entity_id(EntityType.COMPANY, "TSMC")
    nvda_id = build_entity_id(EntityType.COMPANY, "NVIDIA")
    msft_id = build_entity_id(EntityType.COMPANY, "Microsoft")
    risk_id = build_entity_id(EntityType.RISK_FACTOR, "Export Controls")

    entities = [
        ResolvedEntity(entity_id=tsmc_id, canonical_name="TSMC", entity_type=EntityType.COMPANY, aliases=["TSM"]),
        ResolvedEntity(entity_id=nvda_id, canonical_name="NVIDIA", entity_type=EntityType.COMPANY, aliases=["NVDA"]),
        ResolvedEntity(entity_id=msft_id, canonical_name="Microsoft", entity_type=EntityType.COMPANY, aliases=["MSFT"]),
        ResolvedEntity(entity_id=risk_id, canonical_name="Export Controls", entity_type=EntityType.RISK_FACTOR),
    ]
    relations = [
        ResolvedRelation(
            source_entity_id=tsmc_id,
            source_name="TSMC",
            source_type=EntityType.COMPANY,
            target_entity_id=nvda_id,
            target_name="NVIDIA",
            target_type=EntityType.COMPANY,
            relation_type=CoreRelationType.SUPPLIES_TO.value,
            epistemic_status=EpistemicStatus.ASSERTED,
            properties={"node": "3nm"},
            valid_from="2024-01-01",
            provenance_quote="TSMC supplies advanced wafers to NVIDIA.",
            chunk_id="chunk-1",
            chunk_key="k1",
            confidence=0.95,
        ),
        ResolvedRelation(
            source_entity_id=tsmc_id,
            source_name="TSMC",
            source_type=EntityType.COMPANY,
            target_entity_id=nvda_id,
            target_name="NVIDIA",
            target_type=EntityType.COMPANY,
            relation_type=CoreRelationType.PARTNERS_WITH.value,
            epistemic_status=EpistemicStatus.ASSERTED,
            provenance_quote="TSMC partners with NVIDIA on CoWoS packaging.",
            chunk_id="chunk-2",
            chunk_key="k2",
            confidence=0.90,
        ),
        ResolvedRelation(
            source_entity_id=nvda_id,
            source_name="NVIDIA",
            source_type=EntityType.COMPANY,
            target_entity_id=msft_id,
            target_name="Microsoft",
            target_type=EntityType.COMPANY,
            relation_type=CoreRelationType.SUPPLIES_TO.value,
            epistemic_status=EpistemicStatus.ASSERTED,
            provenance_quote="NVIDIA supplies Blackwell GPUs to Microsoft.",
            chunk_id="chunk-3",
            chunk_key="k3",
            confidence=0.92,
        ),
        ResolvedRelation(
            source_entity_id=nvda_id,
            source_name="NVIDIA",
            source_type=EntityType.COMPANY,
            target_entity_id=risk_id,
            target_name="Export Controls",
            target_type=EntityType.RISK_FACTOR,
            relation_type=CoreRelationType.HAS_RISK.value,
            epistemic_status=EpistemicStatus.HYPOTHETICAL,
            provenance_quote="If export rules tighten, revenue could decline.",
            chunk_id="chunk-4",
            chunk_key="k4",
            confidence=0.80,
        ),
    ]
    decisions = [
        AliasMergeDecision(
            entity_type=EntityType.COMPANY,
            canonical_name="TSMC",
            merged_aliases=["TSM", "TSMC"],
            tier="tier1_lexical",
            reason="Metadata seed",
        )
    ]
    return ResolvedGraphCorpus(entities=entities, relations=relations, merge_decisions=decisions)


def test_upsert_corpus_and_communities_batches_safely() -> None:
    driver = FakeDriver()
    store = Neo4jGraphStore(driver, config=Neo4jStoreConfig(database="neo4j", batch_size=2))
    corpus = _sample_corpus()

    report = store.upsert_corpus(corpus)
    assert report.entities_upserted == 4
    assert report.relations_upserted == 4
    assert report.decision_traces_upserted == 1

    queries = [q for _db, q, _p in driver.executed]
    assert any("CREATE CONSTRAINT entity_id_unique" in q for q in queries)
    assert any("MERGE (src)-[r:SUPPLIES_TO {edge_key: row.edge_key}]->(tgt)" in q for q in queries)
    assert any("MERGE (src)-[r:PARTNERS_WITH {edge_key: row.edge_key}]->(tgt)" in q for q in queries)
    assert any("MERGE (d:DecisionTrace" in q for q in queries)

    # Verify properties_json and unique edge_keys for distinct relation types between same entities
    rel_params = [
        row
        for _db, q, params in driver.executed
        if "MERGE (src)-[r:" in q
        for row in params.get("rows", [])
    ]
    edge_keys = {r["edge_key"] for r in rel_params}
    assert len(edge_keys) == 4
    assert any(json.loads(r["properties_json"]) == {"node": "3nm"} for r in rel_params)

    comm_count = store.upsert_communities(
        [CommunitySummary(community_id="comm-0001", title="AI Chip Chain", summary="TSMC -> NVDA -> MSFT", member_entity_ids=[corpus.entities[0].entity_id], member_names=["TSMC"], size=1)]
    )
    assert comm_count == 1
    assert any("MERGE (c:Community" in q for _db, q, _p in driver.executed)


def test_store_rejects_disallowed_labels_and_relation_types() -> None:
    driver = FakeDriver()
    store = Neo4jGraphStore(driver)

    with pytest.raises(ValueError, match="Disallowed Neo4j entity label"):
        store.find_entity_seeds("TSMC", entity_type="Company) DETACH DELETE (n")

    with pytest.raises(ValueError, match="Disallowed Neo4j relation type"):
        store.get_1hop_neighbors("id-1", relation_type="SUPPLIES_TO]->(x) DETACH DELETE x //")

    with pytest.raises(ValueError, match="cannot be empty"):
        store.find_entity_seeds("   ")

    with pytest.raises(ValueError, match="distinct"):
        store.find_shortest_path("id-1", "id-1")


def test_parameterized_read_tools_and_hop_clamping() -> None:
    def responder(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "toLower(e.canonical_name) CONTAINS" in query:
            return [
                {
                    "entity_id": "id-tsmc",
                    "canonical_name": "TSMC",
                    "entity_type": "Company",
                    "aliases": ["TSM"],
                    "description": "",
                }
            ]
        if "MATCH (e:Entity {entity_id: $entity_id})-[r]-(n:Entity)" in query:
            return [
                {
                    "direction": "outgoing",
                    "relation_type": "SUPPLIES_TO",
                    "neighbor_id": "id-nvda",
                    "neighbor_name": "NVIDIA",
                    "neighbor_type": "Company",
                    "epistemic_status": "asserted",
                    "valid_from": "2024-01-01",
                    "valid_to": None,
                    "provenance_quote": "TSMC supplies NVIDIA.",
                    "chunk_id": "chunk-1",
                    "confidence": 0.95,
                    "properties_json": '{"node": "3nm"}',
                }
            ]
        if "shortestPath" in query:
            return [
                {
                    "node_ids": ["id-tsmc", "id-nvda", "id-msft"],
                    "node_names": ["TSMC", "NVIDIA", "Microsoft"],
                    "relation_types": ["SUPPLIES_TO", "SUPPLIES_TO"],
                    "provenance_quotes": ["q1", "q2"],
                    "chunk_ids": ["c1", "c2"],
                }
            ]
        if "MATCH (c:Community" in query or "IN_COMMUNITY]->(c:Community)" in query:
            return [
                {
                    "community_id": "comm-0001",
                    "title": "AI Supply Chain",
                    "summary": "TSMC supplies NVIDIA and Microsoft.",
                    "size": 3,
                    "member_entity_ids": ["id-tsmc", "id-nvda", "id-msft"],
                    "member_names": ["TSMC", "NVIDIA", "Microsoft"],
                }
            ]
        return []

    driver = FakeDriver(read_responder=responder)
    store = Neo4jGraphStore(driver, config=Neo4jStoreConfig(max_allowed_hops=5))

    seeds = store.find_entity_seeds("TSMC", entity_type="Company")
    assert len(seeds) == 1 and seeds[0].canonical_name == "TSMC"

    neighbors = store.get_1hop_neighbors("id-tsmc", relation_type="SUPPLIES_TO", valid_at="2025-01-01")
    assert len(neighbors) == 1
    assert neighbors[0].properties == {"node": "3nm"}

    path = store.find_shortest_path("id-tsmc", "id-msft", max_hops=99)
    assert path is not None and path.node_names == ["TSMC", "NVIDIA", "Microsoft"]
    # Verify max_hops was clamped to 5 in the generated Cypher
    path_queries = [q for _db, q, _p in driver.executed if "shortestPath" in q]
    assert "[*1..5]" in path_queries[0]

    comms = store.get_community_summary(entity_id="id-tsmc")
    assert len(comms) == 1 and comms[0].community_id == "comm-0001"


def test_communities_aggregates_distinct_edge_weights_and_skips_hypothetical() -> None:
    corpus = _sample_corpus()
    tsmc_id = corpus.entities[0].entity_id
    nvda_id = corpus.entities[1].entity_id
    risk_id = corpus.entities[3].entity_id

    graph = build_networkx_graph(corpus, include_hypothetical=False)
    assert graph[tsmc_id][nvda_id]["weight"] == pytest.approx(1.85)  # 0.95 + 0.90 combined
    assert not graph.has_edge(nvda_id, risk_id)  # hypothetical skipped by default

    summaries = detect_and_summarize_communities(corpus, min_size=2)
    assert len(summaries) >= 1
    assert summaries[0].community_id == "comm-0001"
    assert "TSMC" in summaries[0].member_names
    assert "NVIDIA" in summaries[0].member_names