from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from ingestion.schemas import DocumentChunk, ParsedFiling
from storage.qdrant.client import build_chunk_payload
from storage.qdrant.embeddings import DenseEmbeddingBackend, SparseEmbeddingBackend
from storage.qdrant.schemas import (
    QdrantStoreConfig,
    QdrantUpsertReport,
    RetrievedChunk,
    SearchMode,
)

logger = logging.getLogger(__name__)

_KEYWORD_PAYLOAD_FIELDS = (
    "ticker",
    "cik",
    "form_type",
    "document_role",
    "canonical_section",
    "chunk_type",
    "document_key",
    "accession_number",
    "items",
    "neo4j_node_ids",
    "content_hash",
)
_DATE_PAYLOAD_FIELDS = ("filing_date", "period_of_report")


class QdrantChunkStore:
    """Manages hybrid dense + BM25 Qdrant indexing and search for SEC DocumentChunks."""

    def __init__(
        self,
        client: QdrantClient,
        dense_embedder: DenseEmbeddingBackend,
        sparse_embedder: SparseEmbeddingBackend,
        config: QdrantStoreConfig | None = None,
    ) -> None:
        self.client = client
        self.dense_embedder = dense_embedder
        self.sparse_embedder = sparse_embedder
        self.config = config or QdrantStoreConfig()

    def ensure_collection(self) -> None:
        """Create the hybrid collection and (when remote/requested) payload indexes."""
        name = self.config.collection_name
        if self.client.collection_exists(name):
            return

        self.client.create_collection(
            collection_name=name,
            vectors_config={
                self.config.dense_vector_name: models.VectorParams(
                    size=self.dense_embedder.dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                self.config.sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        should_index = (
            self.config.create_payload_indexes
            if self.config.create_payload_indexes is not None
            else not self.config.use_local
        )
        if not should_index:
            return

        for field_name in _KEYWORD_PAYLOAD_FIELDS:
            self.client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        for date_field in _DATE_PAYLOAD_FIELDS:
            self.client.create_payload_index(
                collection_name=name,
                field_name=date_field,
                field_schema=models.PayloadSchemaType.DATETIME,
            )
        self.client.create_payload_index(
            collection_name=name,
            field_name="chunk_index",
            field_schema=models.PayloadSchemaType.INTEGER,
        )

    def _fetch_existing_state(
        self, chunk_ids: list[str]
    ) -> dict[str, tuple[str | None, list[str]]]:
        """Look up existing content_hash and neo4j_node_ids for incremental sync."""
        if not chunk_ids:
            return {}
        records = self.client.retrieve(
            collection_name=self.config.collection_name,
            ids=chunk_ids,
            with_payload=["content_hash", "neo4j_node_ids"],
            with_vectors=False,
        )
        state: dict[str, tuple[str | None, list[str]]] = {}
        for rec in records:
            payload = rec.payload or {}
            state[str(rec.id)] = (
                payload.get("content_hash"),
                sorted(payload.get("neo4j_node_ids") or []),
            )
        return state

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        chunk_entity_ids: dict[str, list[str]] | None = None,
    ) -> QdrantUpsertReport:
        """Incrementally upsert chunks: skip unchanged, patch node IDs, embed only changes."""
        self.ensure_collection()
        entity_map = chunk_entity_ids or {}
        report = QdrantUpsertReport(total_chunks=len(chunks))
        if not chunks:
            return report

        batch_size = max(1, self.config.batch_size)
        for start in range(0, len(chunks), batch_size):
            batch = list(chunks[start : start + batch_size])
            existing = self._fetch_existing_state([c.chunk_id for c in batch])

            to_embed: list[tuple[DocumentChunk, dict[str, Any]]] = []
            for chunk in batch:
                node_ids = sorted(set(entity_map.get(chunk.chunk_id, [])))
                payload = build_chunk_payload(chunk, neo4j_node_ids=node_ids)
                prev = existing.get(chunk.chunk_id)

                if prev is not None and prev[0] == payload["content_hash"]:
                    if prev[1] == node_ids:
                        report.skipped_unchanged += 1
                    else:
                        self.client.set_payload(
                            collection_name=self.config.collection_name,
                            payload={"neo4j_node_ids": node_ids},
                            points=[chunk.chunk_id],
                        )
                        report.payload_only_updated += 1
                    continue

                to_embed.append((chunk, payload))

            if not to_embed:
                continue

            texts = [c.embedding_text for c, _ in to_embed]
            dense_vecs = self.dense_embedder.embed_documents(texts)
            sparse_vecs = self.sparse_embedder.embed_sparse(texts)

            points = [
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        self.config.dense_vector_name: d_vec,
                        self.config.sparse_vector_name: s_vec,
                    },
                    payload=payload,
                )
                for (chunk, payload), d_vec, s_vec in zip(
                    to_embed, dense_vecs, sparse_vecs, strict=True
                )
            ]
            self.client.upsert(
                collection_name=self.config.collection_name,
                points=points,
            )
            report.embedded_and_upserted += len(points)
            logger.info(
                "Qdrant batch %d-%d: upserted %d points.",
                start + 1,
                start + len(batch),
                len(points),
            )

        logger.info(
            "Qdrant sync complete: %d upserted, %d payload-only, %d skipped.",
            report.embedded_and_upserted,
            report.payload_only_updated,
            report.skipped_unchanged,
        )
        return report

    def upsert_filings(
        self,
        filings: Sequence[ParsedFiling],
        chunk_entity_ids: dict[str, list[str]] | None = None,
    ) -> QdrantUpsertReport:
        """Flatten ParsedFilings and upsert all chunks incrementally."""
        all_chunks = [chunk for filing in filings for chunk in filing.chunks]
        return self.upsert_chunks(all_chunks, chunk_entity_ids=chunk_entity_ids)

    @staticmethod
    def _build_filter(
        ticker: str | None = None,
        tickers: Sequence[str] | None = None,
        cik: str | None = None,
        form_type: str | None = None,
        form_types: Sequence[str] | None = None,
        document_role: str | None = None,
        canonical_section: str | None = None,
        canonical_sections: Sequence[str] | None = None,
        item: str | None = None,
        chunk_type: str | None = None,
        neo4j_node_id: str | None = None,
        period_from: str | None = None,
        period_to: str | None = None,
        filing_from: str | None = None,
        filing_to: str | None = None,
    ) -> models.Filter | None:
        """Build a Qdrant payload Filter from optional metadata, RBAC lists, and date bounds."""
        conditions: list[models.Condition] = []
        for key, value in (
            ("ticker", ticker),
            ("cik", cik),
            ("form_type", form_type),
            ("document_role", document_role),
            ("canonical_section", canonical_section),
            ("items", item),
            ("chunk_type", chunk_type),
            ("neo4j_node_ids", neo4j_node_id),
        ):
            if value:
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )
        for key, values in (
            ("ticker", tickers),
            ("form_type", form_types),
            ("canonical_section", canonical_sections),
        ):
            if values:
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchAny(any=list(values)),
                    )
                )
        for date_key, start, end in (
            ("period_of_report", period_from, period_to),
            ("filing_date", filing_from, filing_to),
        ):
            if start or end:
                conditions.append(
                    models.FieldCondition(
                        key=date_key,
                        range=models.DatetimeRange(gte=start, lte=end),
                    )
                )
        return models.Filter(must=conditions) if conditions else None

    @staticmethod
    def _to_retrieved_chunk(pt: models.ScoredPoint | models.Record) -> RetrievedChunk:
        payload = pt.payload or {}
        score = getattr(pt, "score", 1.0)
        return RetrievedChunk(
            chunk_id=str(pt.id),
            score=float(score if score is not None else 1.0),
            chunk_key=str(payload.get("chunk_key", "")),
            ticker=str(payload.get("ticker", "")),
            form_type=str(payload.get("form_type", "")),
            canonical_section=str(payload.get("canonical_section", "")),
            chunk_type=str(payload.get("chunk_type", "")),
            text=str(payload.get("text", "")),
            neo4j_node_ids=list(payload.get("neo4j_node_ids") or []),
            payload=dict(payload),
        )

    def search(
        self,
        query: str,
        mode: SearchMode | str = SearchMode.HYBRID,
        limit: int = 8,
        ticker: str | None = None,
        tickers: Sequence[str] | None = None,
        cik: str | None = None,
        form_type: str | None = None,
        form_types: Sequence[str] | None = None,
        document_role: str | None = None,
        canonical_section: str | None = None,
        canonical_sections: Sequence[str] | None = None,
        item: str | None = None,
        chunk_type: str | None = None,
        neo4j_node_id: str | None = None,
        period_from: str | None = None,
        period_to: str | None = None,
        filing_from: str | None = None,
        filing_to: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search Qdrant via semantic-only, bm25-only, or hybrid (RRF) retrieval."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Search query cannot be empty.")

        resolved_mode = SearchMode(mode)
        query_filter = self._build_filter(
            ticker=ticker,
            tickers=tickers,
            cik=cik,
            form_type=form_type,
            form_types=form_types,
            document_role=document_role,
            canonical_section=canonical_section,
            canonical_sections=canonical_sections,
            item=item,
            chunk_type=chunk_type,
            neo4j_node_id=neo4j_node_id,
            period_from=period_from,
            period_to=period_to,
            filing_from=filing_from,
            filing_to=filing_to,
        )

        if resolved_mode == SearchMode.SEMANTIC:
            response = self.client.query_points(
                collection_name=self.config.collection_name,
                query=self.dense_embedder.embed_query(cleaned),
                using=self.config.dense_vector_name,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        elif resolved_mode == SearchMode.BM25:
            response = self.client.query_points(
                collection_name=self.config.collection_name,
                query=self.sparse_embedder.embed_sparse([cleaned])[0],
                using=self.config.sparse_vector_name,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        else:
            dense_q = self.dense_embedder.embed_query(cleaned)
            sparse_q = self.sparse_embedder.embed_sparse([cleaned])[0]
            prefetch_limit = max(limit * 3, 20)
            response = self.client.query_points(
                collection_name=self.config.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_q,
                        using=self.config.dense_vector_name,
                        limit=prefetch_limit,
                        filter=query_filter,
                    ),
                    models.Prefetch(
                        query=sparse_q,
                        using=self.config.sparse_vector_name,
                        limit=prefetch_limit,
                        filter=query_filter,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )

        return [self._to_retrieved_chunk(pt) for pt in response.points]

    def hybrid_search(
        self,
        query: str,
        limit: int = 8,
        ticker: str | None = None,
        form_type: str | None = None,
        canonical_section: str | None = None,
        chunk_type: str | None = None,
        neo4j_node_id: str | None = None,
        period_from: str | None = None,
        period_to: str | None = None,
    ) -> list[RetrievedChunk]:
        """Convenience wrapper for hybrid (dense + BM25 RRF) retrieval."""
        return self.search(
            query=query,
            mode=SearchMode.HYBRID,
            limit=limit,
            ticker=ticker,
            form_type=form_type,
            canonical_section=canonical_section,
            chunk_type=chunk_type,
            neo4j_node_id=neo4j_node_id,
            period_from=period_from,
            period_to=period_to,
        )

    def get_chunks_by_ids(self, chunk_ids: Sequence[str]) -> list[RetrievedChunk]:
        """Fetch full Qdrant chunks by their deterministic chunk_ids."""
        unique_ids = list(dict.fromkeys(cid for cid in chunk_ids if cid))
        if not unique_ids:
            return []
        records = self.client.retrieve(
            collection_name=self.config.collection_name,
            ids=unique_ids,
            with_payload=True,
            with_vectors=False,
        )
        return [self._to_retrieved_chunk(rec) for rec in records]
