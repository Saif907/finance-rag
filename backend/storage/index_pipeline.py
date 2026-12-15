from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from app.core.config import settings
from app.core.logging import configure_logging
from extraction.entity_resolver import (
    EntityAdjudicationBackend,
    EntityResolutionConfig,
    OpenAIEntityAdjudicator,
    ResolvedGraphCorpus,
    resolve_entities_and_relations,
)
from extraction.extractor import (
    ExtractionBackend,
    ExtractorConfig,
    OpenAICompatibleBackend,
    extract_chunks_async,
    select_high_signal_chunks,
)
from extraction.relation_filter import (
    RuntimeEdgeFilterConfig,
    RuntimeFilterReport,
    filter_runtime_edges,
)
from extraction.schemas import CoreRelationType, ExtractionMode
from ingestion.pipeline import ingest_local_directory
from ingestion.schemas import ParsedFiling
from storage.neo4j import (
    CommunitySummarizerBackend,
    Neo4jGraphStore,
    Neo4jStoreConfig,
    Neo4jUpsertReport,
    OpenAICommunitySummarizer,
    create_neo4j_driver,
    detect_and_summarize_communities,
)
from storage.qdrant import (
    DenseEmbeddingBackend,
    FastEmbedSparseBM25,
    OpenRouterDenseEmbedder,
    QdrantChunkStore,
    QdrantStoreConfig,
    QdrantUpsertReport,
    SparseEmbeddingBackend,
    create_qdrant_client,
    load_processed_filings,
)

logger = logging.getLogger(__name__)
_BACKEND_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class IndexPipelineConfig:
    """Configuration for the full Extraction + Neo4j + Qdrant indexing pipeline."""

    data_dir: Path = _BACKEND_DIR.parent / "data"
    processed_dir: Path = _BACKEND_DIR / "output" / "processed"
    extraction_cache_dir: Path = _BACKEND_DIR / "output" / "extractions"
    corpus_output_path: Path = _BACKEND_DIR / "output" / "resolved_corpus.json"
    reingest_html: bool = False
    from_corpus: bool = False
    tickers: set[str] | None = None
    promoted_relations: frozenset[str] = field(default_factory=frozenset)
    run_neo4j: bool = True
    run_qdrant: bool = True
    use_llm_adjudicator: bool = True
    use_llm_communities: bool = False
    provider: str = "auto"
    max_concurrency: int = 5
    requests_per_minute: float | None = None


class IndexPipelineReport(BaseModel):
    """End-to-end summary of ingested filings, graph resolution, and DB upserts."""

    model_config = ConfigDict(extra="forbid")

    filings_loaded: int = 0
    total_chunks: int = 0
    high_signal_chunks: int = 0
    extracted_chunks: int = 0
    failed_chunks: int = 0
    filter_report: RuntimeFilterReport | None = None
    neo4j_report: Neo4jUpsertReport | None = None
    qdrant_report: QdrantUpsertReport | None = None


def _load_or_ingest_filings(config: IndexPipelineConfig) -> list[ParsedFiling]:
    """Either re-ingest raw HTML or load persisted ParsedFiling JSONs."""
    if config.reingest_html:
        return ingest_local_directory(
            data_dir=config.data_dir,
            output_dir=config.processed_dir,
            tickers=config.tickers,
        )

    filings = load_processed_filings(config.processed_dir)
    if config.tickers:
        allowed = {t.strip().upper() for t in config.tickers}
        filings = [f for f in filings if f.metadata.ticker.upper() in allowed]
    return filings


async def run_index_pipeline(
    config: IndexPipelineConfig | None = None,
    extraction_backend: ExtractionBackend | None = None,
    adjudicator: EntityAdjudicationBackend | None = None,
    community_summarizer: CommunitySummarizerBackend | None = None,
    neo4j_store: Neo4jGraphStore | None = None,
    qdrant_store: QdrantChunkStore | None = None,
    dense_embedder: DenseEmbeddingBackend | None = None,
    sparse_embedder: SparseEmbeddingBackend | None = None,
) -> IndexPipelineReport:
    """Run extraction, entity resolution, Neo4j upsert, and Qdrant hybrid indexing."""
    cfg = config or IndexPipelineConfig()
    logger.info("[1/5] Loading SEC filings (reingest=%s, tickers=%s)...", cfg.reingest_html, cfg.tickers)
    filings = _load_or_ingest_filings(cfg)
    report = IndexPipelineReport(
        filings_loaded=len(filings),
        total_chunks=sum(len(f.chunks) for f in filings),
    )
    logger.info("[1/5] Loaded %d filing(s), %d total chunks.", report.filings_loaded, report.total_chunks)
    if not filings:
        return report

    corpus = ResolvedGraphCorpus()
    if cfg.run_neo4j:
        if cfg.from_corpus:
            if not cfg.corpus_output_path.is_file():
                raise FileNotFoundError(
                    f"Resolved corpus not found at '{cfg.corpus_output_path}'. Run without --from-corpus first."
                )
            corpus = ResolvedGraphCorpus.model_validate_json(
                cfg.corpus_output_path.read_text(encoding="utf-8")
            )
            logger.info(
                "[2/5-3/5] Loaded existing resolved corpus (%d entities, %d relations) from %s.",
                len(corpus.entities),
                len(corpus.relations),
                cfg.corpus_output_path,
            )
        else:
            allowed_rels = frozenset(
                {member.value for member in CoreRelationType} | set(cfg.promoted_relations)
            )
            ext_cfg = ExtractorConfig(
                mode=ExtractionMode.LOCKED,
                locked_relations=allowed_rels,
                max_concurrency=cfg.max_concurrency,
                requests_per_minute=cfg.requests_per_minute,
                cache_dir=cfg.extraction_cache_dir,
            )
            high_signal = select_high_signal_chunks(filings, ext_cfg)
            report.high_signal_chunks = len(high_signal)
            logger.info("[2/5] Selected %d high-signal chunks for extraction.", report.high_signal_chunks)

            backend = extraction_backend or OpenAICompatibleBackend(provider=cfg.provider)
            raw_results, failed_ids = await extract_chunks_async(
                high_signal, backend, config=ext_cfg
            )
            report.extracted_chunks = len(raw_results)
            report.failed_chunks = len(failed_ids)

            chunk_texts = {c.chunk_id: c.text for c in high_signal}
            filtered_results, filter_report = filter_runtime_edges(
                raw_results,
                chunk_texts=chunk_texts,
                config=RuntimeEdgeFilterConfig(allowed_relations=allowed_rels),
            )
            report.filter_report = filter_report
            logger.info(
                "[3/5] Edge filter kept %d / %d edges.",
                filter_report.kept_edges,
                filter_report.total_input_edges,
            )

            resolved_adj = adjudicator
            if resolved_adj is None and cfg.use_llm_adjudicator:
                resolved_adj = OpenAIEntityAdjudicator()

            corpus = await resolve_entities_and_relations(
                extraction_results=filtered_results,
                filing_metadata=[f.metadata for f in filings],
                adjudicator=resolved_adj,
                config=EntityResolutionConfig(),
            )
            cfg.corpus_output_path.parent.mkdir(parents=True, exist_ok=True)
            cfg.corpus_output_path.write_text(
                corpus.model_dump_json(indent=2), encoding="utf-8"
            )

        summ = community_summarizer
        if summ is None and cfg.use_llm_communities:
            summ = OpenAICommunitySummarizer()
        communities = detect_and_summarize_communities(corpus, summarizer=summ)
        logger.info("[4/5] Upserting graph + %d communities to Neo4j...", len(communities))

        if neo4j_store is not None:
            n_report = neo4j_store.upsert_corpus(corpus)
            n_report.communities_upserted = neo4j_store.upsert_communities(communities)
            report.neo4j_report = n_report
        else:
            driver = create_neo4j_driver()
            try:
                store = Neo4jGraphStore(
                    driver, config=Neo4jStoreConfig(database=settings.NEO4J_DATABASE)
                )
                n_report = store.upsert_corpus(corpus)
                n_report.communities_upserted = store.upsert_communities(communities)
                report.neo4j_report = n_report
            finally:
                driver.close()
    elif cfg.corpus_output_path.is_file():
        corpus = ResolvedGraphCorpus.model_validate_json(
            cfg.corpus_output_path.read_text(encoding="utf-8")
        )

    if cfg.run_qdrant:
        logger.info("[5/5] Upserting %d chunks to Qdrant...", report.total_chunks)
        q_store = qdrant_store
        if q_store is None:
            q_client = create_qdrant_client(QdrantStoreConfig())
            q_dense = dense_embedder or OpenRouterDenseEmbedder()
            q_sparse = sparse_embedder or FastEmbedSparseBM25()
            q_store = QdrantChunkStore(q_client, q_dense, q_sparse)
        report.qdrant_report = q_store.upsert_filings(
            filings, chunk_entity_ids=corpus.chunk_entity_ids
        )

    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SEC GraphRAG Neo4j + Qdrant indexes.")
    parser.add_argument("--reingest", action="store_true", help="Re-parse raw HTML from data_dir.")
    parser.add_argument("--from-corpus", action="store_true", help="Skip extraction; load output/resolved_corpus.json.")
    parser.add_argument("--tickers", nargs="*", help="Optional ticker filter (e.g. TSM NVDA MSFT).")
    parser.add_argument("--skip-neo4j", action="store_true", help="Skip extraction & Neo4j; run Qdrant only.")
    parser.add_argument("--skip-qdrant", action="store_true", help="Skip Qdrant; run extraction & Neo4j only.")
    parser.add_argument("--llm-communities", action="store_true", help="Use LLM to summarize communities.")
    parser.add_argument("--provider", default="auto", choices=("auto", "gemini", "openrouter", "groq"), help="LLM provider for extraction.")
    parser.add_argument("--concurrency", type=int, default=5, help="Max concurrent extraction requests.")
    parser.add_argument("--rpm", type=float, default=None, help="Optional requests-per-minute throttle.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    configure_logging()
    args = _parse_args(argv)
    cfg = IndexPipelineConfig(
        reingest_html=args.reingest,
        from_corpus=args.from_corpus,
        tickers=set(args.tickers) if args.tickers else None,
        run_neo4j=not args.skip_neo4j,
        run_qdrant=not args.skip_qdrant,
        use_llm_communities=args.llm_communities,
        provider=args.provider,
        max_concurrency=max(1, args.concurrency),
        requests_per_minute=args.rpm,
    )
    report = asyncio.run(run_index_pipeline(cfg))
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
