from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from extraction.extractor import _LLMEntityItem, _LLMExtractionPayload, _LLMRelationItem
from extraction.schemas import CoreRelationType, EntityType
from ingestion.schemas import (
    CanonicalSection,
    ChunkType,
    DocumentChunk,
    DocumentRole,
    FilingMetadata,
    FormType,
    ParsedFiling,
    build_chunk_id,
    build_chunk_key,
    build_content_hash,
)
from storage.index_pipeline import IndexPipelineConfig, run_index_pipeline
from storage.neo4j import Neo4jGraphStore, Neo4jStoreConfig
from storage.qdrant import QdrantChunkStore, QdrantStoreConfig, SearchMode


class FakeExtractionBackend:
    model_name = "fake-extractor"

    async def extract(self, system_prompt: str, user_prompt: str) -> _LLMExtractionPayload:
        return _LLMExtractionPayload(
            entities=[
                _LLMEntityItem(name="TSMC", entity_type=EntityType.COMPANY),
                _LLMEntityItem(name="NVIDIA", entity_type=EntityType.COMPANY),
                _LLMEntityItem(name="USG", entity_type=EntityType.REGULATOR_OR_BODY),
            ],
            relations=[
                _LLMRelationItem(
                    source_name="TSMC",
                    source_type=EntityType.COMPANY,
                    target_name="NVIDIA",
                    target_type=EntityType.COMPANY,
                    relation_type=CoreRelationType.SUPPLIES_TO.value,
                    valid_from="2025-01-26",
                    provenance_quote="TSMC supplies advanced wafers to NVIDIA.",
                ),
                _LLMRelationItem(
                    source_name="NVIDIA",
                    source_type=EntityType.COMPANY,
                    target_name="USG",
                    target_type=EntityType.REGULATOR_OR_BODY,
                    relation_type=CoreRelationType.REGULATED_BY.value,
                    valid_from="2025-01-26",
                    provenance_quote="USG imposed export licensing on H100 products.",
                ),
            ],
        )


class FakeDenseEmbedder:
    dimension = 4

    def __init__(self) -> None:
        self.doc_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [[1.0, 0.2, 0.2, 0.1] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [1.0, 0.2, 0.2, 0.1]


class FakeSparseEmbedder:
    def embed_sparse(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=[1, 2], values=[1.0, 0.5])
            for _ in texts
        ]


class FakeResult:
    def __iter__(self):
        return iter([])

    def consume(self) -> None:
        return None


class FakeSession:
    def __init__(self, driver: FakeDriver) -> None:
        self.driver = driver

    def __enter__(self) -> FakeSession:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def run(self, query: str, params: dict[str, Any] | None = None) -> FakeResult:
        self.driver.queries.append(query)
        return FakeResult()


class FakeDriver:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def session(self, database: str | None = None) -> FakeSession:
        return FakeSession(self)


def _write_sample_processed(processed_dir: Path) -> DocumentChunk:
    text = (
        "TSMC supplies advanced wafers to NVIDIA. "
        "USG imposed export licensing on H100 products."
    )
    meta = FilingMetadata(
        ticker="NVDA",
        cik="1045810",
        company_name="NVIDIA Corporation",
        form_type=FormType.FORM_10K,
        accession_number="0001045810-25-000023",
        document_key="0001045810-25-000023",
        source_file="data/NVDA/nvda_10k.htm",
        period_of_report=date(2025, 1, 26),
        sha256="a" * 64,
    )
    ckey = build_chunk_key(
        meta.document_key,
        DocumentRole.PRIMARY,
        CanonicalSection.BUSINESS_OVERVIEW,
        0,
    )
    chunk = DocumentChunk(
        chunk_id=build_chunk_id(ckey),
        chunk_key=ckey,
        document_key=meta.document_key,
        accession_number=meta.accession_number,
        ticker=meta.ticker,
        cik=meta.cik,
        company_name=meta.company_name,
        form_type=meta.form_type,
        period_of_report=meta.period_of_report,
        document_role=DocumentRole.PRIMARY,
        source_file=meta.source_file,
        canonical_section=CanonicalSection.BUSINESS_OVERVIEW,
        raw_section_title="Item 1. Business",
        chunk_type=ChunkType.NARRATIVE,
        chunk_index=0,
        text=text,
        embedding_text=f"[NVDA] {text}",
        token_count=25,
        content_hash=build_content_hash(text),
    )
    pf = ParsedFiling.from_chunks(meta, [chunk])
    out = processed_dir / "NVDA"
    out.mkdir(parents=True, exist_ok=True)
    (out / "0001045810-25-000023__primary.json").write_text(
        pf.model_dump_json(), encoding="utf-8"
    )
    return chunk


@pytest.mark.asyncio
async def test_run_index_pipeline_end_to_end_and_incremental_skip(tmp_path: Path) -> None:
    processed_dir = tmp_path / "processed"
    chunk = _write_sample_processed(processed_dir)

    driver = FakeDriver()
    neo4j_store = Neo4jGraphStore(driver, config=Neo4jStoreConfig(database="neo4j"))
    dense = FakeDenseEmbedder()
    qdrant_store = QdrantChunkStore(
        QdrantClient(":memory:"),
        dense,
        FakeSparseEmbedder(),
        config=QdrantStoreConfig(collection_name="test_pipe", use_local=True),
    )

    cfg = IndexPipelineConfig(
        processed_dir=processed_dir,
        extraction_cache_dir=tmp_path / "extractions",
        corpus_output_path=tmp_path / "resolved_corpus.json",
        tickers={"NVDA"},
        use_llm_adjudicator=False,
        use_llm_communities=False,
    )

    # First full run: extracts, writes Neo4j + communities, embeds Qdrant with neo4j_node_ids
    r1 = await run_index_pipeline(
        config=cfg,
        extraction_backend=FakeExtractionBackend(),
        neo4j_store=neo4j_store,
        qdrant_store=qdrant_store,
    )
    assert r1.filings_loaded == 1
    assert r1.extracted_chunks == 1
    assert r1.failed_chunks == 0
    assert r1.filter_report is not None and r1.filter_report.kept_edges == 2
    assert r1.neo4j_report is not None and r1.neo4j_report.relations_upserted == 2
    assert r1.neo4j_report.communities_upserted >= 1
    assert r1.qdrant_report is not None and r1.qdrant_report.embedded_and_upserted == 1
    assert cfg.corpus_output_path.is_file()

    # Verify Qdrant chunk received resolved neo4j_node_ids
    hits = qdrant_store.search("TSMC NVIDIA", mode=SearchMode.HYBRID, limit=1)
    assert len(hits) == 1
    assert hits[0].chunk_id == chunk.chunk_id
    assert len(hits[0].neo4j_node_ids) == 3

    # Second run with run_neo4j=False loads resolved_corpus.json and skips unchanged Qdrant chunk
    cfg_q_only = IndexPipelineConfig(
        processed_dir=processed_dir,
        corpus_output_path=cfg.corpus_output_path,
        tickers={"NVDA"},
        run_neo4j=False,
    )
    r2 = await run_index_pipeline(config=cfg_q_only, qdrant_store=qdrant_store)
    assert r2.qdrant_report is not None
    assert r2.qdrant_report.skipped_unchanged == 1
    assert r2.qdrant_report.embedded_and_upserted == 0
    assert dense.doc_calls == 1

    # Third run with from_corpus=True skips extraction and writes Neo4j directly
    driver2 = FakeDriver()
    neo4j_store2 = Neo4jGraphStore(driver2, config=Neo4jStoreConfig())
    cfg_from_corpus = IndexPipelineConfig(
        processed_dir=processed_dir,
        corpus_output_path=cfg.corpus_output_path,
        from_corpus=True,
        tickers={"NVDA"},
        use_llm_communities=False,
    )
    r3 = await run_index_pipeline(
        config=cfg_from_corpus,
        neo4j_store=neo4j_store2,
        qdrant_store=qdrant_store,
    )
    assert r3.extracted_chunks == 0
    assert r3.neo4j_report is not None and r3.neo4j_report.relations_upserted == 2
    assert r3.qdrant_report is not None and r3.qdrant_report.skipped_unchanged == 1
