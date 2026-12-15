from __future__ import annotations

import logging
from pathlib import Path

from ingestion.chunking import ChunkingConfig, chunk_document_blocks
from ingestion.parsers import parse_html_blocks
from ingestion.schemas import FilingMetadata, ParsedFiling
from ingestion.sources import discover_filing_paths, load_local_filing

logger = logging.getLogger(__name__)


def ingest_html(
    html_text: str,
    metadata: FilingMetadata,
    chunk_config: ChunkingConfig | None = None,
    parser_version: str = "1.0.0",
) -> ParsedFiling:
    """Parse and chunk an in-memory SEC HTML document into a validated ParsedFiling."""
    blocks = parse_html_blocks(
        html_text=html_text,
        form_type=metadata.form_type,
        document_role=metadata.document_role,
        filing_items=metadata.items,
    )
    chunks = chunk_document_blocks(
        blocks=blocks,
        metadata=metadata,
        config=chunk_config,
    )
    return ParsedFiling.from_chunks(
        metadata=metadata,
        chunks=chunks,
        parser_version=parser_version,
    )


def ingest_local_file(
    file_path: Path,
    chunk_config: ChunkingConfig | None = None,
    parser_version: str = "1.0.0",
) -> ParsedFiling:
    """Load, parse, and chunk a single local SEC HTML filing."""
    loaded = load_local_filing(file_path)
    return ingest_html(
        html_text=loaded.html_text,
        metadata=loaded.metadata,
        chunk_config=chunk_config,
        parser_version=parser_version,
    )


def ingest_local_directory(
    data_dir: Path,
    output_dir: Path | None = None,
    tickers: set[str] | None = None,
    chunk_config: ChunkingConfig | None = None,
    parser_version: str = "1.0.0",
) -> list[ParsedFiling]:
    """Ingest all SEC filings under data_dir and optionally persist JSON artifacts."""
    loaded_filings = [
        load_local_filing(path)
        for path in discover_filing_paths(data_dir=data_dir, tickers=tickers)
    ]

    logger.info("Discovered %d SEC filing(s) under %s.", len(loaded_filings), data_dir)

    # Harmonize tickers across filings sharing the same CIK (e.g. 'TSM' vs folder 'TSMC').
    cik_to_ticker: dict[str, str] = {}
    for loaded in loaded_filings:
        cik = loaded.metadata.cik
        ticker = loaded.metadata.ticker
        if not cik:
            continue
        if cik not in cik_to_ticker or len(ticker) < len(cik_to_ticker[cik]):
            cik_to_ticker[cik] = ticker

    results: list[ParsedFiling] = []
    for loaded in loaded_filings:
        meta = loaded.metadata
        if meta.cik and cik_to_ticker.get(meta.cik) and cik_to_ticker[meta.cik] != meta.ticker:
            meta = meta.model_copy(update={"ticker": cik_to_ticker[meta.cik]})

        parsed = ingest_html(
            html_text=loaded.html_text,
            metadata=meta,
            chunk_config=chunk_config,
            parser_version=parser_version,
        )
        results.append(parsed)
        logger.info(
            "Ingested %s %s (%s): %d narrative + %d table chunks (%d tokens).",
            meta.ticker,
            meta.form_type.value,
            meta.document_role.value,
            parsed.narrative_chunk_count,
            parsed.table_chunk_count,
            parsed.total_tokens,
        )

        if output_dir is not None:
            role_slug = meta.document_role.value.lower().replace(".", "_")
            target_dir = Path(output_dir) / meta.ticker
            target_dir.mkdir(parents=True, exist_ok=True)
            out_file = target_dir / f"{meta.document_key}__{role_slug}.json"
            out_file.write_text(parsed.model_dump_json(indent=2), encoding="utf-8")

    return results
