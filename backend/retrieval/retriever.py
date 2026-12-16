from __future__ import annotations

import logging
from collections import OrderedDict

from retrieval.reranker import NoOpReranker, RerankerBackend
from retrieval.schemas import (
    EvidenceItem,
    EvidenceSource,
    RBACContext,
    RetrievalBundle,
    RetrievalQuery,
    RetrievalStrategy,
)
from storage.neo4j.schemas import CommunitySummary, EntitySeed, GraphNeighbor, GraphPathResult
from storage.neo4j.store import Neo4jGraphStore
from storage.qdrant.schemas import RetrievedChunk
from storage.qdrant.store import QdrantChunkStore

logger = logging.getLogger(__name__)


def deduplicate_neighbors(neighbors: list[GraphNeighbor]) -> list[GraphNeighbor]:
    """Collapse repeated (direction, relation_type, neighbor_id) edges across filing years."""
    grouped: OrderedDict[tuple[str, str, str], GraphNeighbor] = OrderedDict()
    for nb in neighbors:
        key = (nb.direction, nb.relation_type, nb.neighbor_id)
        prev = grouped.get(key)
        if prev is None:
            grouped[key] = nb
            continue

        best = nb if (nb.confidence, nb.valid_from or "") > (prev.confidence, prev.valid_from or "") else prev
        other = prev if best is nb else nb
        merged_props = dict(best.properties)
        extra_chunks = sorted(
            {cid for cid in (best.chunk_id, other.chunk_id, *merged_props.get("also_chunk_ids", [])) if cid}
        )
        if len(extra_chunks) > 1:
            merged_props["also_chunk_ids"] = extra_chunks
        grouped[key] = best.model_copy(update={"properties": merged_props})
    return list(grouped.values())


class HybridRetriever:
    """Unified Qdrant + Neo4j retriever with reranking, edge dedup, and RBAC checks."""

    def __init__(
        self,
        qdrant_store: QdrantChunkStore,
        neo4j_store: Neo4jGraphStore | None = None,
        reranker: RerankerBackend | None = None,
    ) -> None:
        self.qdrant_store = qdrant_store
        self.neo4j_store = neo4j_store
        self.reranker: RerankerBackend = reranker or NoOpReranker()

    @staticmethod
    def _resolve_field_scope(
        requested: str | None,
        allowed_values: list[str] | None,
        *,
        upper: bool = False,
    ) -> tuple[bool, str | None, list[str] | None]:
        """Return (is_allowed, single_value, multi_values) under RBAC."""
        norm = (lambda s: s.strip().upper()) if upper else (lambda s: s.strip())
        allowed = [norm(v) for v in allowed_values if v.strip()] if allowed_values is not None else None

        if requested:
            req_val = norm(requested)
            if allowed is not None and req_val not in allowed:
                return False, None, None
            return True, req_val, None

        if allowed is not None:
            if not allowed:
                return False, None, None
            return True, None, sorted(set(allowed))
        return True, None, None

    @staticmethod
    def _has_rbac_restrictions(rbac: RBACContext) -> bool:
        return any(
            x is not None
            for x in (
                rbac.allowed_tickers,
                rbac.allowed_forms,
                rbac.allowed_sections,
                rbac.user_roles,
            )
        )

    @staticmethod
    def _chunk_allowed_by_rbac(chunk: RetrievedChunk, rbac: RBACContext) -> bool:
        if rbac.allowed_tickers is not None:
            if chunk.ticker.upper() not in {t.upper() for t in rbac.allowed_tickers}:
                return False
        if rbac.allowed_forms is not None:
            if chunk.form_type.upper() not in {f.upper() for f in rbac.allowed_forms}:
                return False
        if rbac.allowed_sections is not None:
            if chunk.canonical_section not in set(rbac.allowed_sections):
                return False
        if rbac.user_roles is not None:
            doc_roles = chunk.payload.get("access_roles")
            if doc_roles and not (set(rbac.user_roles) & set(doc_roles)):
                return False
        return True

    def _filter_chunks_rbac(
        self,
        chunks: list[RetrievedChunk],
        rbac: RBACContext,
    ) -> list[RetrievedChunk]:
        return [c for c in chunks if self._chunk_allowed_by_rbac(c, rbac)]

    def _allowed_chunk_ids(self, chunk_ids: list[str], rbac: RBACContext) -> set[str]:
        unique_ids = [cid for cid in dict.fromkeys(chunk_ids) if cid]
        if not unique_ids:
            return set()
        fetched = self.qdrant_store.get_chunks_by_ids(unique_ids)
        return {c.chunk_id for c in self._filter_chunks_rbac(fetched, rbac)}

    def _search_qdrant(self, req: RetrievalQuery) -> tuple[list[RetrievedChunk], bool]:
        ok_t, single_t, multi_t = self._resolve_field_scope(req.ticker, req.rbac.allowed_tickers, upper=True)
        ok_f, single_f, multi_f = self._resolve_field_scope(req.form_type, req.rbac.allowed_forms, upper=True)
        ok_s, single_s, multi_s = self._resolve_field_scope(req.canonical_section, req.rbac.allowed_sections)
        if not (ok_t and ok_f and ok_s):
            logger.warning(
                "RBAC blocked Qdrant search (role=%s, ticker=%s, form=%s, section=%s).",
                req.rbac.role,
                req.ticker,
                req.form_type,
                req.canonical_section,
            )
            return [], False

        fetch_k = req.top_k * 3 if req.rerank else req.top_k
        candidates = self.qdrant_store.search(
            query=req.query,
            mode=req.search_mode,
            limit=max(fetch_k, req.top_k),
            ticker=single_t,
            tickers=multi_t,
            form_type=single_f,
            form_types=multi_f,
            document_role=req.document_role,
            canonical_section=single_s,
            canonical_sections=multi_s,
            item=req.item,
            chunk_type=req.chunk_type,
            neo4j_node_id=req.neo4j_node_id,
            period_from=req.period_from,
            period_to=req.period_to,
            filing_from=req.filing_from,
            filing_to=req.filing_to,
        )
        candidates = self._filter_chunks_rbac(candidates, req.rbac)
        if not candidates or not req.rerank or isinstance(self.reranker, NoOpReranker):
            final = candidates[: req.top_k]
            logger.info(
                "Qdrant search returned %d/%d chunks (mode=%s, reranked=False).",
                len(final),
                len(candidates),
                req.search_mode.value,
            )
            return final, False

        hits = self.reranker.rerank(
            query=req.query,
            documents=[c.text for c in candidates],
            top_n=req.top_k,
        )
        reranked = [
            candidates[h.index].model_copy(update={"score": h.score})
            for h in hits
        ]
        logger.info(
            "Qdrant search returned %d/%d chunks (mode=%s, reranked=True).",
            len(reranked),
            len(candidates),
            req.search_mode.value,
        )
        return reranked, True

    def _resolve_seeds(self, req: RetrievalQuery, chunks: list[RetrievedChunk]) -> list[EntitySeed]:
        if self.neo4j_store is None:
            return []
        seeds: list[EntitySeed] = []
        seen_ids: set[str] = set()
        for name in req.entity_names:
            for seed in self.neo4j_store.find_entity_seeds(name, limit=2):
                if seed.entity_id not in seen_ids:
                    seen_ids.add(seed.entity_id)
                    seeds.append(seed)
        if not seeds:
            for c in chunks[:3]:
                for eid in c.neo4j_node_ids[:2]:
                    if eid not in seen_ids:
                        seen_ids.add(eid)
                        seeds.append(
                            EntitySeed(entity_id=eid, canonical_name=eid, entity_type="Entity")
                        )
            if seeds:
                logger.info("Using %d Neo4j seed ID(s) from top Qdrant chunks.", len(seeds))
        return seeds

    def _expand_neighbors(
        self,
        entity_ids: list[str],
        req: RetrievalQuery,
    ) -> list[GraphNeighbor]:
        if self.neo4j_store is None or not entity_ids:
            return []
        raw: list[GraphNeighbor] = []
        for eid in entity_ids[:4]:
            raw.extend(
                self.neo4j_store.get_1hop_neighbors(
                    entity_id=eid,
                    relation_type=req.relation_type,
                    valid_at=req.valid_at,
                    include_hypothetical=req.rbac.include_hypothetical_risks,
                    limit=15,
                )
            )
        deduped = deduplicate_neighbors(raw)
        if not self._has_rbac_restrictions(req.rbac):
            return deduped

        allowed = self._allowed_chunk_ids([nb.chunk_id for nb in deduped], req.rbac)
        filtered = [nb for nb in deduped if nb.chunk_id in allowed]
        if len(filtered) < len(deduped):
            logger.info(
                "RBAC filtered Neo4j neighbors: %d -> %d (role=%s).",
                len(deduped),
                len(filtered),
                req.rbac.role,
            )
        return filtered

    def _filter_paths_rbac(
        self,
        paths: list[GraphPathResult],
        rbac: RBACContext,
    ) -> list[GraphPathResult]:
        if not paths or not self._has_rbac_restrictions(rbac):
            return paths
        all_cids = [cid for p in paths for cid in p.chunk_ids]
        allowed = self._allowed_chunk_ids(all_cids, rbac)
        filtered = [p for p in paths if all(cid in allowed for cid in p.chunk_ids)]
        if len(filtered) < len(paths):
            logger.info(
                "RBAC filtered Neo4j paths: %d -> %d (role=%s).",
                len(paths),
                len(filtered),
                rbac.role,
            )
        return filtered

    def _hydrate_graph_chunks(
        self,
        existing_chunks: list[RetrievedChunk],
        chunk_ids: list[str],
        rbac: RBACContext,
    ) -> list[RetrievedChunk]:
        known = {c.chunk_id for c in existing_chunks}
        missing = [cid for cid in chunk_ids if cid and cid not in known]
        if not missing:
            return existing_chunks
        fetched = self._filter_chunks_rbac(
            self.qdrant_store.get_chunks_by_ids(missing[:8]),
            rbac,
        )
        if fetched:
            logger.info("Hydrated %d additional Qdrant chunk(s) from Neo4j citations.", len(fetched))
        return [*existing_chunks, *fetched]

    @staticmethod
    def _build_evidence_items(
        chunks: list[RetrievedChunk],
        neighbors: list[GraphNeighbor],
        paths: list[GraphPathResult],
        communities: list[CommunitySummary],
    ) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        for c in chunks:
            items.append(
                EvidenceItem(
                    source=EvidenceSource.QDRANT_CHUNK,
                    score=c.score,
                    text=c.text,
                    chunk_id=c.chunk_id,
                    chunk_key=c.chunk_key,
                    ticker=c.ticker,
                    form_type=c.form_type,
                    period_of_report=c.payload.get("period_of_report"),
                    entity_ids=c.neo4j_node_ids,
                    metadata={"canonical_section": c.canonical_section, "chunk_type": c.chunk_type},
                )
            )
        for p in paths:
            chain = " -> ".join(
                f"{n} [{r}]" if i < len(p.relation_types) else n
                for i, (n, r) in enumerate(zip(p.node_names, [*p.relation_types, ""]))
            )
            items.append(
                EvidenceItem(
                    source=EvidenceSource.NEO4J_PATH,
                    score=1.0,
                    text=f"Path: {chain}\nQuotes: {' | '.join(q for q in p.provenance_quotes if q)}",
                    entity_ids=p.node_ids,
                    metadata={"chunk_ids": p.chunk_ids},
                )
            )
        for nb in neighbors:
            items.append(
                EvidenceItem(
                    source=EvidenceSource.NEO4J_NEIGHBOR,
                    score=nb.confidence,
                    text=f"[{nb.direction}] {nb.relation_type} -> {nb.neighbor_name}: {nb.provenance_quote}",
                    chunk_id=nb.chunk_id or None,
                    valid_from=nb.valid_from,
                    valid_to=nb.valid_to,
                    entity_ids=[nb.neighbor_id],
                    metadata={"epistemic_status": nb.epistemic_status},
                )
            )
        for comm in communities:
            items.append(
                EvidenceItem(
                    source=EvidenceSource.NEO4J_COMMUNITY,
                    score=1.0,
                    text=f"{comm.title}: {comm.summary}",
                    entity_ids=comm.member_entity_ids,
                    metadata={"community_id": comm.community_id, "size": comm.size},
                )
            )
        return items

    def retrieve(self, req: RetrievalQuery) -> RetrievalBundle:
        """Execute hybrid Qdrant + Neo4j retrieval according to strategy."""
        strategy = (
            RetrievalStrategy.VECTOR_HYBRID
            if req.strategy == RetrievalStrategy.AUTO
            else req.strategy
        )
        chunks, reranked = self._search_qdrant(req)
        neighbors: list[GraphNeighbor] = []
        paths: list[GraphPathResult] = []
        communities: list[CommunitySummary] = []

        if self.neo4j_store is not None:
            if strategy == RetrievalStrategy.GLOBAL_SUMMARY:
                seeds = self._resolve_seeds(req, chunks) if req.entity_names else []
                if seeds:
                    communities = self.neo4j_store.get_community_summary(
                        entity_id=seeds[0].entity_id, limit=5
                    )
                else:
                    communities = self.neo4j_store.get_community_summary(limit=5)
            elif strategy == RetrievalStrategy.MULTI_HOP:
                seeds = self._resolve_seeds(req, chunks)
                raw_paths: list[GraphPathResult] = []
                for i in range(len(seeds)):
                    for j in range(i + 1, len(seeds)):
                        path = self.neo4j_store.find_shortest_path(
                            seeds[i].entity_id, seeds[j].entity_id, max_hops=req.max_hops
                        )
                        if path is not None:
                            raw_paths.append(path)
                paths = self._filter_paths_rbac(raw_paths, req.rbac)
                neighbors = self._expand_neighbors([s.entity_id for s in seeds], req)
                cite_ids = [cid for p in paths for cid in p.chunk_ids] + [
                    nb.chunk_id for nb in neighbors[:4]
                ]
                chunks = self._hydrate_graph_chunks(chunks, cite_ids, req.rbac)
            elif strategy == RetrievalStrategy.TEMPORAL_DIFF:
                chunks.sort(
                    key=lambda c: c.payload.get("period_of_report") or "",
                    reverse=True,
                )
                seeds = self._resolve_seeds(req, chunks)
                neighbors = self._expand_neighbors([s.entity_id for s in seeds], req)
            else:
                if req.expand_graph:
                    seeds = self._resolve_seeds(req, chunks)
                    neighbors = self._expand_neighbors([s.entity_id for s in seeds], req)

        evidence = self._build_evidence_items(chunks, neighbors, paths, communities)
        logger.info(
            "Retrieval complete (strategy=%s): %d chunks, %d neighbors, %d paths, %d communities.",
            strategy.value,
            len(chunks),
            len(neighbors),
            len(paths),
            len(communities),
        )
        return RetrievalBundle(
            query=req.query,
            strategy_used=strategy,
            chunks=chunks,
            graph_neighbors=neighbors,
            graph_paths=paths,
            communities=communities,
            evidence_items=evidence,
            reranked=reranked,
        )