from __future__ import annotations

import json
import logging
import re
import uuid
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, LiteralString, cast

from neo4j import Driver

from extraction.entity_resolver import ResolvedGraphCorpus
from extraction.schemas import EntityType
from storage.neo4j.schemas import (
    CommunitySummary,
    EntitySeed,
    GraphNeighbor,
    GraphPathResult,
    Neo4jStoreConfig,
    Neo4jUpsertReport,
)

logger = logging.getLogger(__name__)

_ALLOWED_ENTITY_LABELS = frozenset(member.value for member in EntityType)
_SAFE_REL_TYPE_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,48}$")
_TRACE_UUID_NAMESPACE = uuid.UUID("4b2d8a19-1c3e-4f7a-9b21-8e5d3a7c2201")

_SCHEMA_STATEMENTS: tuple[LiteralString, ...] = (
    "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
    "CREATE CONSTRAINT community_id_unique IF NOT EXISTS FOR (c:Community) REQUIRE c.community_id IS UNIQUE",
    "CREATE CONSTRAINT decision_trace_id_unique IF NOT EXISTS FOR (d:DecisionTrace) REQUIRE d.trace_id IS UNIQUE",
    "CREATE INDEX entity_canonical_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.canonical_name)",
    "CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)",
)


def _validate_entity_label(label: str) -> str:
    """Ensure dynamic node label is in the closed EntityType allowlist."""
    if label not in _ALLOWED_ENTITY_LABELS:
        raise ValueError(f"Disallowed Neo4j entity label: '{label}'.")
    return label


def _validate_relation_type(rel_type: str) -> str:
    """Ensure dynamic relationship type is safe UPPER_SNAKE_CASE."""
    cleaned = rel_type.strip().upper()
    if not _SAFE_REL_TYPE_RE.match(cleaned):
        raise ValueError(f"Disallowed Neo4j relation type: '{rel_type}'.")
    return cleaned


def _chunk_rows(rows: Sequence[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    step = max(1, size)
    return [list(rows[i : i + step]) for i in range(0, len(rows), step)]


class Neo4jGraphStore:
    """Manages idempotent Neo4j AuraDB writes and safe parameterized graph tools."""

    def __init__(
        self,
        driver: Driver,
        config: Neo4jStoreConfig | None = None,
    ) -> None:
        self.driver = driver
        self.config = config or Neo4jStoreConfig()

    def _run_write(
        self, query: LiteralString, params: dict[str, Any] | None = None
    ) -> None:
        with self.driver.session(database=self.config.database) as session:
            session.run(query, params or {}).consume()

    def _run_read(
        self, query: LiteralString, params: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        with self.driver.session(database=self.config.database) as session:
            return [dict(rec) for rec in session.run(query, params or {})]

    def ensure_schema(self) -> None:
        """Create uniqueness constraints and indexes idempotently."""
        for stmt in _SCHEMA_STATEMENTS:
            self._run_write(stmt)

    def upsert_corpus(self, corpus: ResolvedGraphCorpus) -> Neo4jUpsertReport:
        """Idempotently upsert entities, temporal edges, and :DecisionTrace records."""
        self.ensure_schema()
        report = Neo4jUpsertReport()

        # 1. Batch entities by validated EntityType label
        entities_by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ent in corpus.entities:
            label = _validate_entity_label(ent.entity_type.value)
            entities_by_label[label].append(
                {
                    "entity_id": ent.entity_id,
                    "canonical_name": ent.canonical_name,
                    "entity_type": label,
                    "aliases": list(ent.aliases),
                    "description": ent.description,
                }
            )

        for label, rows in entities_by_label.items():
            cypher = (
                "UNWIND $rows AS row "
                "MERGE (e:Entity {entity_id: row.entity_id}) "
                f"SET e:{label}, "
                "e.canonical_name = row.canonical_name, "
                "e.entity_type = row.entity_type, "
                "e.aliases = row.aliases, "
                "e.description = row.description"
            )
            for batch in _chunk_rows(rows, self.config.batch_size):
                self._run_write(cast(LiteralString, cypher), {"rows": batch})
                report.entities_upserted += len(batch)

        # 2. Batch temporal relations by validated relation_type + deterministic edge_key
        rels_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rel in corpus.relations:
            rtype = _validate_relation_type(rel.relation_type)
            edge_key = f"{rel.source_entity_id}::{rtype}::{rel.target_entity_id}::{rel.chunk_id}"
            rels_by_type[rtype].append(
                {
                    "edge_key": edge_key,
                    "source_entity_id": rel.source_entity_id,
                    "target_entity_id": rel.target_entity_id,
                    "epistemic_status": rel.epistemic_status.value,
                    "detail": rel.detail,
                    "properties_json": json.dumps(rel.properties, sort_keys=True),
                    "valid_from": rel.valid_from,
                    "valid_to": rel.valid_to,
                    "provenance_quote": rel.provenance_quote,
                    "chunk_id": rel.chunk_id,
                    "chunk_key": rel.chunk_key,
                    "confidence": float(rel.confidence),
                }
            )

        for rtype, rows in rels_by_type.items():
            cypher = (
                "UNWIND $rows AS row "
                "MATCH (src:Entity {entity_id: row.source_entity_id}) "
                "MATCH (tgt:Entity {entity_id: row.target_entity_id}) "
                f"MERGE (src)-[r:{rtype} {{edge_key: row.edge_key}}]->(tgt) "
                "SET r.epistemic_status = row.epistemic_status, "
                "r.detail = row.detail, "
                "r.properties_json = row.properties_json, "
                "r.valid_from = row.valid_from, "
                "r.valid_to = row.valid_to, "
                "r.provenance_quote = row.provenance_quote, "
                "r.chunk_id = row.chunk_id, "
                "r.chunk_key = row.chunk_key, "
                "r.confidence = row.confidence"
            )
            for batch in _chunk_rows(rows, self.config.batch_size):
                self._run_write(cast(LiteralString, cypher), {"rows": batch})
                report.relations_upserted += len(batch)

        # 3. Log entity resolution decisions as :DecisionTrace nodes
        trace_rows = [
            {
                "trace_id": str(
                    uuid.uuid5(
                        _TRACE_UUID_NAMESPACE,
                        f"{d.entity_type.value}::{d.canonical_name}::{d.tier}::{','.join(sorted(d.merged_aliases))}",
                    )
                ),
                "entity_type": d.entity_type.value,
                "canonical_name": d.canonical_name,
                "merged_aliases": list(d.merged_aliases),
                "tier": d.tier,
                "reason": d.reason,
            }
            for d in corpus.merge_decisions
        ]
        if trace_rows:
            trace_cypher = (
                "UNWIND $rows AS row "
                "MERGE (d:DecisionTrace {trace_id: row.trace_id}) "
                "SET d.entity_type = row.entity_type, "
                "d.canonical_name = row.canonical_name, "
                "d.merged_aliases = row.merged_aliases, "
                "d.tier = row.tier, "
                "d.reason = row.reason"
            )
            for batch in _chunk_rows(trace_rows, self.config.batch_size):
                self._run_write(trace_cypher, {"rows": batch})
                report.decision_traces_upserted += len(batch)

        logger.info(
            "Neo4j upsert complete: %d entities, %d relations, %d decision traces.",
            report.entities_upserted,
            report.relations_upserted,
            report.decision_traces_upserted,
        )
        return report

    def upsert_communities(
        self, summaries: Sequence[CommunitySummary]
    ) -> int:
        """Persist pre-computed CommunitySummary nodes and :IN_COMMUNITY links."""
        if not summaries:
            return 0
        self.ensure_schema()

        rows = [
            {
                "community_id": c.community_id,
                "title": c.title,
                "summary": c.summary,
                "size": c.size,
                "member_entity_ids": list(c.member_entity_ids),
            }
            for c in summaries
        ]
        cypher = (
            "UNWIND $rows AS row "
            "MERGE (c:Community {community_id: row.community_id}) "
            "SET c.title = row.title, c.summary = row.summary, c.size = row.size "
            "WITH c, row "
            "UNWIND row.member_entity_ids AS eid "
            "MATCH (e:Entity {entity_id: eid}) "
            "MERGE (e)-[:IN_COMMUNITY]->(c)"
        )
        for batch in _chunk_rows(rows, self.config.batch_size):
            self._run_write(cypher, {"rows": batch})
        logger.info("Neo4j upserted %d community summary node(s).", len(rows))
        return len(rows)

    # ==========================================================
    # Parameterized Read Tools (Safe Replacement for Text2Cypher)
    # ==========================================================

    def find_entity_seeds(
        self,
        query: str,
        entity_type: str | None = None,
        limit: int = 5,
    ) -> list[EntitySeed]:
        """Find canonical entity seeds matching query across name and aliases."""
        cleaned = query.strip().lower()
        if not cleaned:
            raise ValueError("Entity seed query cannot be empty.")

        validated_type = _validate_entity_label(entity_type) if entity_type else None
        cypher = (
            "MATCH (e:Entity) "
            "WHERE ($entity_type IS NULL OR e.entity_type = $entity_type) "
            "AND (toLower(e.canonical_name) CONTAINS $q "
            "     OR any(al IN coalesce(e.aliases, []) WHERE toLower(al) CONTAINS $q)) "
            "RETURN e.entity_id AS entity_id, "
            "       e.canonical_name AS canonical_name, "
            "       e.entity_type AS entity_type, "
            "       coalesce(e.aliases, []) AS aliases, "
            "       coalesce(e.description, '') AS description "
            "ORDER BY CASE WHEN toLower(e.canonical_name) = $q THEN 0 ELSE 1 END, "
            "         size(e.canonical_name) ASC "
            "LIMIT $limit"
        )
        records = self._run_read(
            cypher,
            {"q": cleaned, "entity_type": validated_type, "limit": max(1, limit)},
        )
        return [EntitySeed(**rec) for rec in records]

    def get_1hop_neighbors(
        self,
        entity_id: str,
        relation_type: str | None = None,
        valid_at: str | None = None,
        include_hypothetical: bool = False,
        limit: int = 25,
    ) -> list[GraphNeighbor]:
        """Fetch 1-hop incoming/outgoing relationships with optional temporal bounds."""
        validated_rel = _validate_relation_type(relation_type) if relation_type else None
        cypher = (
            "MATCH (e:Entity {entity_id: $entity_id})-[r]-(n:Entity) "
            "WHERE ($rel_type IS NULL OR type(r) = $rel_type) "
            "AND ($include_hypothetical OR coalesce(r.epistemic_status, 'asserted') <> 'hypothetical') "
            "AND ($valid_at IS NULL OR ("
            "     (r.valid_from IS NULL OR r.valid_from <= $valid_at) "
            " AND (r.valid_to IS NULL OR r.valid_to >= $valid_at))) "
            "RETURN CASE WHEN startNode(r).entity_id = $entity_id THEN 'outgoing' ELSE 'incoming' END AS direction, "
            "       type(r) AS relation_type, "
            "       n.entity_id AS neighbor_id, "
            "       n.canonical_name AS neighbor_name, "
            "       n.entity_type AS neighbor_type, "
            "       coalesce(r.epistemic_status, 'asserted') AS epistemic_status, "
            "       r.valid_from AS valid_from, "
            "       r.valid_to AS valid_to, "
            "       coalesce(r.provenance_quote, '') AS provenance_quote, "
            "       coalesce(r.chunk_id, '') AS chunk_id, "
            "       coalesce(r.confidence, 0.0) AS confidence, "
            "       coalesce(r.properties_json, '{}') AS properties_json "
            "ORDER BY confidence DESC "
            "LIMIT $limit"
        )
        records = self._run_read(
            cypher,
            {
                "entity_id": entity_id,
                "rel_type": validated_rel,
                "valid_at": valid_at,
                "include_hypothetical": include_hypothetical,
                "limit": max(1, limit),
            },
        )
        neighbors: list[GraphNeighbor] = []
        for rec in records:
            raw_props = rec.pop("properties_json", "{}")
            props = json.loads(raw_props) if isinstance(raw_props, str) else {}
            neighbors.append(GraphNeighbor(**rec, properties=props))
        return neighbors

    def find_shortest_path(
        self,
        source_entity_id: str,
        target_entity_id: str,
        max_hops: int = 4,
    ) -> GraphPathResult | None:
        """Find a bounded shortest path between two canonical Neo4j entities."""
        if source_entity_id == target_entity_id:
            raise ValueError("source_entity_id and target_entity_id must be distinct.")

        bounded_hops = max(1, min(max_hops, self.config.max_allowed_hops))
        cypher = (
            "MATCH (a:Entity {entity_id: $src_id}), (b:Entity {entity_id: $tgt_id}) "
            f"MATCH p = shortestPath((a)-[*1..{bounded_hops}]-(b)) "
            "RETURN [n IN nodes(p) | n.entity_id] AS node_ids, "
            "       [n IN nodes(p) | n.canonical_name] AS node_names, "
            "       [r IN relationships(p) | type(r)] AS relation_types, "
            "       [r IN relationships(p) | coalesce(r.provenance_quote, '')] AS provenance_quotes, "
            "       [r IN relationships(p) | coalesce(r.chunk_id, '')] AS chunk_ids "
            "LIMIT 1"
        )
        records = self._run_read(
            cast(LiteralString, cypher),
            {"src_id": source_entity_id, "tgt_id": target_entity_id},
        )
        return GraphPathResult(**records[0]) if records else None

    def get_community_summary(
        self,
        community_id: str | None = None,
        entity_id: str | None = None,
        limit: int = 5,
    ) -> list[CommunitySummary]:
        """Fetch pre-computed community summaries globally or for a specific entity."""
        if community_id:
            cypher = (
                "MATCH (c:Community {community_id: $cid}) "
                "OPTIONAL MATCH (e:Entity)-[:IN_COMMUNITY]->(c) "
                "RETURN c.community_id AS community_id, "
                "       coalesce(c.title, '') AS title, "
                "       coalesce(c.summary, '') AS summary, "
                "       coalesce(c.size, 0) AS size, "
                "       collect(e.entity_id) AS member_entity_ids, "
                "       collect(e.canonical_name) AS member_names"
            )
            records = self._run_read(cypher, {"cid": community_id})
        elif entity_id:
            cypher = (
                "MATCH (:Entity {entity_id: $eid})-[:IN_COMMUNITY]->(c:Community) "
                "OPTIONAL MATCH (m:Entity)-[:IN_COMMUNITY]->(c) "
                "RETURN c.community_id AS community_id, "
                "       coalesce(c.title, '') AS title, "
                "       coalesce(c.summary, '') AS summary, "
                "       coalesce(c.size, 0) AS size, "
                "       collect(m.entity_id) AS member_entity_ids, "
                "       collect(m.canonical_name) AS member_names "
                "ORDER BY size DESC LIMIT $limit"
            )
            records = self._run_read(cypher, {"eid": entity_id, "limit": max(1, limit)})
        else:
            cypher = (
                "MATCH (c:Community) "
                "OPTIONAL MATCH (m:Entity)-[:IN_COMMUNITY]->(c) "
                "RETURN c.community_id AS community_id, "
                "       coalesce(c.title, '') AS title, "
                "       coalesce(c.summary, '') AS summary, "
                "       coalesce(c.size, 0) AS size, "
                "       collect(m.entity_id) AS member_entity_ids, "
                "       collect(m.canonical_name) AS member_names "
                "ORDER BY size DESC LIMIT $limit"
            )
            records = self._run_read(cypher, {"limit": max(1, limit)})

        return [CommunitySummary(**rec) for rec in records]